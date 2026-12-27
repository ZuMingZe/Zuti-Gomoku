// Gomoku AI (CPU) - a self-contained Win32 GUI backed by the C++ inference
// runtime.  Only built-in Windows DLLs are used; no Python, PyTorch, CUDA or
// third-party runtime is required.

#include <windows.h>
#include <windowsx.h>
#include <shellapi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "gmk_model.h"
#include "gomoku.h"
#include "resource.h"

namespace {

constexpr wchar_t kWndClass[] = L"GomokuCpuWindow";
constexpr UINT_PTR kAiTimerId = 1;

enum MenuId : UINT {
    ID_NEW_BLACK = 1001,
    ID_NEW_WHITE = 1002,
    ID_AI_VS_AI = 1003,
    ID_ABOUT = 1004,
    ID_EXIT = 1005,
};

enum class Mode {
    HumanBlack,
    HumanWhite,
    AiVsAi,
};

constexpr COLORREF kColorBackground = RGB(246, 243, 237);
constexpr COLORREF kColorCard = RGB(255, 255, 255);
constexpr COLORREF kColorBoard = RGB(232, 200, 136);
constexpr COLORREF kColorBoardShadow = RGB(213, 205, 192);
constexpr COLORREF kColorPieceShadow = RGB(170, 132, 76);
constexpr COLORREF kColorText = RGB(41, 37, 31);
constexpr COLORREF kColorMuted = RGB(121, 112, 99);
constexpr COLORREF kColorGrid = RGB(82, 57, 28);
constexpr COLORREF kColorAccent = RGB(29, 104, 87);
constexpr COLORREF kColorAccentSoft = RGB(222, 238, 232);
constexpr COLORREF kColorBoardBorder = RGB(153, 110, 49);
constexpr COLORREF kColorCardBorder = RGB(227, 220, 207);
constexpr COLORREF kColorMetric = RGB(247, 244, 238);
constexpr COLORREF kColorMetricBorder = RGB(229, 223, 212);
constexpr COLORREF kColorLastMove = RGB(204, 62, 46);
constexpr COLORREF kColorBlackStone = RGB(27, 27, 30);
constexpr COLORREF kColorWhiteStone = RGB(250, 249, 244);
constexpr COLORREF kColorStoneEdge = RGB(63, 51, 38);
constexpr COLORREF kColorBlackHighlight = RGB(91, 91, 97);

struct App {
    HINSTANCE instance = nullptr;
    HWND hwnd = nullptr;
    HMENU menu = nullptr;
    HACCEL accelerators = nullptr;
    UINT dpi = 96;

    gmk::Model model;
    std::wstring modelPath;
    gmk::Board board;
    Mode mode = Mode::HumanBlack;
    bool gameOver = false;
    bool aiTimerActive = false;
    bool hasValue = false;
    bool showCoords = true;
    float lastValue = 0.0f;
    double inferenceMs = 0.0;
    int lastAiAction = -1;
    std::wstring statusText;

    HDC bitmapDc = nullptr;
    HBITMAP bitmap = nullptr;
    HGDIOBJ oldBitmap = nullptr;
    int bitmapWidth = 0;
    int bitmapHeight = 0;

    RECT boardRect{};
    RECT sidebarRect{};
    double gridLeft = 0.0;
    double gridTop = 0.0;
    double cellPx = 0.0;
    double padPx = 0.0;

    HFONT fontTitle = nullptr;
    HFONT fontBody = nullptr;
    HFONT fontSmall = nullptr;
    HFONT fontValue = nullptr;
    HFONT fontCoord = nullptr;

    HBRUSH brushBackground = nullptr;
    HBRUSH brushBoard = nullptr;
    HBRUSH brushBoardShadow = nullptr;
    HBRUSH brushPieceShadow = nullptr;
    HBRUSH brushCard = nullptr;
    HBRUSH brushMetric = nullptr;
    HBRUSH brushBlack = nullptr;
    HBRUSH brushWhite = nullptr;
    HBRUSH brushHighlight = nullptr;
    HBRUSH brushAccent = nullptr;
    HBRUSH brushAccentSoft = nullptr;
    HBRUSH brushStar = nullptr;

    HPEN penGrid = nullptr;
    HPEN penBoard = nullptr;
    HPEN penCard = nullptr;
    HPEN penMetric = nullptr;
    HPEN penPiece = nullptr;
    HPEN penLast = nullptr;
    HPEN penSeparator = nullptr;
};

int Px(const App& app, int logical) {
    return MulDiv(logical, static_cast<int>(app.dpi), 96);
}

int HumanColor(const App& app) {
    if (app.mode == Mode::HumanBlack) {
        return gmk::kBlack;
    }
    if (app.mode == Mode::HumanWhite) {
        return gmk::kWhite;
    }
    return 0;
}

bool IsAiTurn(const App& app) {
    if (app.mode == Mode::AiVsAi) {
        return true;
    }
    return app.board.player() != HumanColor(app);
}

std::wstring FileBaseName(const std::wstring& path) {
    const size_t slash = path.find_last_of(L"\\/");
    return slash == std::wstring::npos ? path : path.substr(slash + 1);
}

std::wstring Shorten(const std::wstring& text, size_t maxChars) {
    if (text.size() <= maxChars || maxChars < 8) {
        return text;
    }
    return text.substr(0, maxChars - 8) + L"..." + text.substr(text.size() - 5);
}

std::wstring WithThousands(unsigned long long value) {
    std::wstring digits = std::to_wstring(value);
    std::wstring result;
    result.reserve(digits.size() + digits.size() / 3);
    const size_t first = digits.size() % 3 == 0 ? 3 : digits.size() % 3;
    for (size_t i = 0; i < digits.size(); ++i) {
        if (i != 0 && (i - first) % 3 == 0) {
            result.push_back(L',');
        }
        result.push_back(digits[i]);
    }
    return result;
}

std::wstring ExeDirectory() {
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD copied = GetModuleFileNameW(nullptr, buffer.data(),
                                                static_cast<DWORD>(buffer.size()));
        if (copied == 0) {
            return L".";
        }
        if (copied < buffer.size()) {
            buffer.resize(copied);
            break;
        }
        buffer.resize(buffer.size() * 2);
    }
    const size_t slash = buffer.find_last_of(L"\\/");
    if (slash == std::wstring::npos) {
        return L".";
    }
    return buffer.substr(0, slash);
}

std::wstring DefaultModelPath() {
    std::wstring dir = ExeDirectory();
    if (!dir.empty() && dir.back() != L'\\' && dir.back() != L'/') {
        dir.push_back(L'\\');
    }
    return dir + L"Zuti-Gomoku1-easy-0.16m.gmk";
}

std::wstring ChooseModelPath() {
    std::wstring path = DefaultModelPath();
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argv != nullptr) {
        if (argc >= 2 && argv[1] != nullptr && argv[1][0] != L'\0') {
            path = argv[1];
        }
        LocalFree(argv);
    }
    return path;
}

UINT SystemDpi() {
    HDC dc = GetDC(nullptr);
    const int dpi = dc != nullptr ? GetDeviceCaps(dc, LOGPIXELSX) : 96;
    if (dc != nullptr) {
        ReleaseDC(nullptr, dc);
    }
    return dpi > 0 ? static_cast<UINT>(dpi) : 96u;
}

HFONT MakeFont(UINT dpi, int points, int weight, const wchar_t* face) {
    return CreateFontW(
        -MulDiv(points, static_cast<int>(dpi), 72), 0, 0, 0, weight, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
        DEFAULT_PITCH | FF_SWISS, face);
}

void InitGraphics(App& app) {
    app.fontTitle = MakeFont(app.dpi, 18, FW_BOLD, L"Microsoft YaHei UI");
    app.fontBody = MakeFont(app.dpi, 10, FW_NORMAL, L"Microsoft YaHei UI");
    app.fontSmall = MakeFont(app.dpi, 9, FW_NORMAL, L"Microsoft YaHei UI");
    app.fontValue = MakeFont(app.dpi, 14, FW_BOLD, L"Segoe UI");
    app.fontCoord = MakeFont(app.dpi, 8, FW_NORMAL, L"Segoe UI");

    app.brushBackground = CreateSolidBrush(kColorBackground);
    app.brushBoard = CreateSolidBrush(kColorBoard);
    app.brushBoardShadow = CreateSolidBrush(kColorBoardShadow);
    app.brushPieceShadow = CreateSolidBrush(kColorPieceShadow);
    app.brushCard = CreateSolidBrush(kColorCard);
    app.brushMetric = CreateSolidBrush(kColorMetric);
    app.brushBlack = CreateSolidBrush(kColorBlackStone);
    app.brushWhite = CreateSolidBrush(kColorWhiteStone);
    app.brushHighlight = CreateSolidBrush(kColorBlackHighlight);
    app.brushAccent = CreateSolidBrush(kColorAccent);
    app.brushAccentSoft = CreateSolidBrush(kColorAccentSoft);
    app.brushStar = CreateSolidBrush(kColorGrid);

    const int hairline = std::max(1, Px(app, 1));
    const int frame = std::max(1, Px(app, 1));
    app.penGrid = CreatePen(PS_SOLID, frame, kColorGrid);
    app.penBoard = CreatePen(PS_SOLID, hairline, kColorBoardBorder);
    app.penCard = CreatePen(PS_SOLID, hairline, kColorCardBorder);
    app.penMetric = CreatePen(PS_SOLID, hairline, kColorMetricBorder);
    app.penPiece = CreatePen(PS_SOLID, hairline, kColorStoneEdge);
    app.penLast = CreatePen(PS_SOLID, std::max(1, Px(app, 2)), kColorLastMove);
    app.penSeparator = CreatePen(PS_SOLID, hairline, kColorCardBorder);
}

void DestroyGraphics(App& app) {
    auto deleteBrush = [](HBRUSH& brush) {
        if (brush != nullptr) {
            DeleteObject(brush);
            brush = nullptr;
        }
    };
    auto deletePen = [](HPEN& pen) {
        if (pen != nullptr) {
            DeleteObject(pen);
            pen = nullptr;
        }
    };
    auto deleteFont = [](HFONT& font) {
        if (font != nullptr) {
            DeleteObject(font);
            font = nullptr;
        }
    };

    deleteBrush(app.brushBackground);
    deleteBrush(app.brushBoard);
    deleteBrush(app.brushBoardShadow);
    deleteBrush(app.brushPieceShadow);
    deleteBrush(app.brushCard);
    deleteBrush(app.brushMetric);
    deleteBrush(app.brushBlack);
    deleteBrush(app.brushWhite);
    deleteBrush(app.brushHighlight);
    deleteBrush(app.brushAccent);
    deleteBrush(app.brushAccentSoft);
    deleteBrush(app.brushStar);

    deletePen(app.penGrid);
    deletePen(app.penBoard);
    deletePen(app.penCard);
    deletePen(app.penMetric);
    deletePen(app.penPiece);
    deletePen(app.penLast);
    deletePen(app.penSeparator);

    deleteFont(app.fontTitle);
    deleteFont(app.fontBody);
    deleteFont(app.fontSmall);
    deleteFont(app.fontValue);
    deleteFont(app.fontCoord);
}

void DestroyBackBuffer(App& app) {
    if (app.bitmapDc != nullptr) {
        if (app.oldBitmap != nullptr) {
            SelectObject(app.bitmapDc, app.oldBitmap);
            app.oldBitmap = nullptr;
        }
        DeleteDC(app.bitmapDc);
        app.bitmapDc = nullptr;
    }
    if (app.bitmap != nullptr) {
        DeleteObject(app.bitmap);
        app.bitmap = nullptr;
    }
    app.bitmapWidth = 0;
    app.bitmapHeight = 0;
}

bool RebuildBackBuffer(App& app, int width, int height) {
    if (width <= 0 || height <= 0) {
        return false;
    }
    if (app.bitmapDc != nullptr && app.bitmapWidth == width && app.bitmapHeight == height) {
        return true;
    }
    DestroyBackBuffer(app);
    HDC screen = GetDC(app.hwnd);
    if (screen == nullptr) {
        return false;
    }
    HDC memory = CreateCompatibleDC(screen);
    HBITMAP bitmap = CreateCompatibleBitmap(screen, width, height);
    ReleaseDC(app.hwnd, screen);
    if (memory == nullptr || bitmap == nullptr) {
        if (memory != nullptr) {
            DeleteDC(memory);
        }
        if (bitmap != nullptr) {
            DeleteObject(bitmap);
        }
        return false;
    }
    app.oldBitmap = SelectObject(memory, bitmap);
    app.bitmapDc = memory;
    app.bitmap = bitmap;
    app.bitmapWidth = width;
    app.bitmapHeight = height;
    return true;
}

void ComputeLayout(App& app, int width, int height) {
    const double scale = app.dpi / 96.0;
    const int margin = static_cast<int>(std::lround(14.0 * scale));
    const int gap = static_cast<int>(std::lround(12.0 * scale));
    const int sidebarWidth = static_cast<int>(std::lround(196.0 * scale));

    int leftWidth = width - 2 * margin - gap - sidebarWidth;
    int availableHeight = height - 2 * margin;
    if (leftWidth < 60) {
        leftWidth = 60;
    }
    if (availableHeight < 60) {
        availableHeight = 60;
    }
    const int side = std::min(leftWidth, availableHeight);
    const int boardLeft = margin + (leftWidth - side) / 2;
    const int boardTop = margin + (availableHeight - side) / 2;
    app.boardRect = {boardLeft, boardTop, boardLeft + side, boardTop + side};

    const int sidebarLeft = margin + leftWidth + gap;
    app.sidebarRect = {sidebarLeft, margin, sidebarLeft + sidebarWidth, height - margin};

    app.padPx = side * 0.085;
    app.cellPx = (side - 2.0 * app.padPx) / static_cast<double>(gmk::kBoardSize - 1);
    app.gridLeft = boardLeft + app.padPx;
    app.gridTop = boardTop + app.padPx;
    app.showCoords = app.padPx >= Px(app, 20) && app.cellPx >= Px(app, 16);
}

void DrawTextLine(HDC dc, const std::wstring& text, RECT rect, HFONT font, COLORREF color,
                  UINT flags) {
    const HGDIOBJ oldFont = SelectObject(dc, font);
    SetTextColor(dc, color);
    SetBkMode(dc, TRANSPARENT);
    DrawTextW(dc, text.c_str(), -1, &rect, flags | DT_NOPREFIX);
    SelectObject(dc, oldFont);
}

int MeasureWrappedHeight(HDC dc, const std::wstring& text, HFONT font, int width) {
    const HGDIOBJ oldFont = SelectObject(dc, font);
    RECT rect{0, 0, width, 0};
    DrawTextW(dc, text.c_str(), -1, &rect, DT_CALCRECT | DT_WORDBREAK | DT_NOPREFIX);
    SelectObject(dc, oldFont);
    return rect.bottom - rect.top;
}

void FillRoundRect(HDC dc, const RECT& rect, int radius, HBRUSH brush, HPEN pen) {
    const HGDIOBJ oldBrush = SelectObject(dc, brush);
    const HGDIOBJ oldPen = SelectObject(dc, pen != nullptr ? pen : GetStockObject(NULL_PEN));
    RoundRect(dc, rect.left, rect.top, rect.right, rect.bottom, radius * 2, radius * 2);
    SelectObject(dc, oldPen);
    SelectObject(dc, oldBrush);
}

void DrawHLine(HDC dc, int left, int right, int y, HPEN pen) {
    const HGDIOBJ oldPen = SelectObject(dc, pen);
    MoveToEx(dc, left, y, nullptr);
    LineTo(dc, right, y);
    SelectObject(dc, oldPen);
}

void FillCircle(HDC dc, double centerX, double centerY, double radius, HBRUSH brush, HPEN pen) {
    const int left = static_cast<int>(std::lround(centerX - radius));
    const int top = static_cast<int>(std::lround(centerY - radius));
    const int right = static_cast<int>(std::lround(centerX + radius));
    const int bottom = static_cast<int>(std::lround(centerY + radius));
    const HGDIOBJ oldBrush = SelectObject(dc, brush);
    const HGDIOBJ oldPen = SelectObject(dc, pen != nullptr ? pen : GetStockObject(NULL_PEN));
    Ellipse(dc, left, top, right, bottom);
    SelectObject(dc, oldPen);
    SelectObject(dc, oldBrush);
}

std::wstring ValueString(const App& app) {
    if (!app.hasValue) {
        return L"--";
    }
    wchar_t buffer[32] = {};
    swprintf_s(buffer, L"%+.2f", app.lastValue);
    return buffer;
}

std::wstring TimeString(const App& app) {
    if (!app.hasValue || app.inferenceMs <= 0.0) {
        return L"--";
    }
    wchar_t buffer[32] = {};
    swprintf_s(buffer, L"%.1f ms", app.inferenceMs);
    return buffer;
}

void DrawMetricBox(HDC dc, const App& app, const RECT& box, const std::wstring& label,
                   const std::wstring& value, bool withBar, float barValue) {
    FillRoundRect(dc, box, Px(app, 7), app.brushMetric, app.penMetric);
    const int pad = Px(app, 9);
    const RECT labelRect{box.left + pad, box.top + pad - Px(app, 1), box.right - pad,
                         box.top + pad + Px(app, 15)};
    DrawTextLine(dc, label, labelRect, app.fontSmall, kColorMuted, DT_LEFT | DT_SINGLELINE);
    const RECT valueRect{box.left + pad, box.top + pad + Px(app, 15), box.right - pad,
                         box.bottom - pad};
    DrawTextLine(dc, value, valueRect, app.fontValue, kColorText, DT_LEFT | DT_SINGLELINE);

    if (withBar) {
        const int barLeft = box.left + pad;
        const int barRight = box.right - pad;
        const int barHeight = std::max(3, Px(app, 5));
        const int barTop = box.bottom - Px(app, 10);
        if (barRight > barLeft) {
            RECT track{barLeft, barTop, barRight, barTop + barHeight};
            FillRoundRect(dc, track, barHeight, app.brushAccentSoft, nullptr);
            float fraction = (barValue + 1.0f) * 0.5f;
            fraction = std::max(0.0f, std::min(1.0f, fraction));
            const int fillRight =
                barLeft + static_cast<int>(std::lround((barRight - barLeft) * fraction));
            if (fillRight > barLeft) {
                RECT fill{barLeft, barTop, fillRight, barTop + barHeight};
                FillRoundRect(dc, fill, barHeight, app.brushAccent, nullptr);
            }
        }
    }
}

void PaintSidebar(const App& app, HDC dc) {
    const RECT card = app.sidebarRect;
    if (card.right <= card.left || card.bottom <= card.top) {
        return;
    }
    FillRoundRect(dc, card, Px(app, 14), app.brushCard, app.penCard);

    const int pad = Px(app, 16);
    const RECT content{card.left + pad, card.top + pad, card.right - pad, card.bottom - pad};
    if (content.right <= content.left || content.bottom <= content.top) {
        return;
    }
    const int saved = SaveDC(dc);
    IntersectClipRect(dc, content.left, content.top, content.right, content.bottom);

    int y = content.top;
    RECT titleRect{content.left, y, content.right, y + Px(app, 33)};
    DrawTextLine(dc, L"五子棋 AI", titleRect, app.fontTitle, kColorText,
                 DT_LEFT | DT_SINGLELINE | DT_VCENTER);
    y += Px(app, 32);
    RECT subtitleRect{content.left, y, content.right, y + Px(app, 18)};
    DrawTextLine(dc, L"CPU · C++ 原生推理", subtitleRect, app.fontSmall, kColorMuted,
                 DT_LEFT | DT_SINGLELINE);
    y += Px(app, 27);
    DrawHLine(dc, content.left, content.right, y, app.penSeparator);
    y += Px(app, 14);

    RECT labelRect{content.left, y, content.right, y + Px(app, 15)};
    DrawTextLine(dc, L"当前状态", labelRect, app.fontSmall, kColorMuted, DT_LEFT | DT_SINGLELINE);
    y += Px(app, 18);

    const int contentWidth = content.right - content.left;
    const int statusHeight = MeasureWrappedHeight(dc, app.statusText, app.fontBody, contentWidth);
    const RECT statusRect{content.left, y, content.right, y + statusHeight + Px(app, 2)};
    DrawTextLine(dc, app.statusText, statusRect, app.fontBody, kColorText,
                 DT_LEFT | DT_WORDBREAK | DT_TOP);
    y += statusHeight + Px(app, 16);

    const int gap = Px(app, 8);
    const int boxWidth = (contentWidth - gap) / 2;
    const int boxHeight = Px(app, 64);
    if (y + boxHeight <= content.bottom) {
        RECT first{content.left, y, content.left + boxWidth, y + boxHeight};
        RECT second{first.right + gap, y, content.right, y + boxHeight};
        DrawMetricBox(dc, app, first, L"AI 估值", ValueString(app), true, app.lastValue);
        DrawMetricBox(dc, app, second, L"推理耗时", TimeString(app), false, 0.0f);
        y += boxHeight + Px(app, 15);
    }

    if (y + Px(app, 82) <= content.bottom) {
        DrawHLine(dc, content.left, content.right, y, app.penSeparator);
        y += Px(app, 12);
        RECT opLabel{content.left, y, content.right, y + Px(app, 15)};
        DrawTextLine(dc, L"操作", opLabel, app.fontSmall, kColorMuted, DT_LEFT | DT_SINGLELINE);
        y += Px(app, 19);
        const wchar_t* lines[] = {
            L"点击棋盘交叉点落子",
            L"菜单「游戏」重新开局",
            L"可选「AI 对 AI」对弈",
        };
        for (const wchar_t* line : lines) {
            if (y + Px(app, 20) > content.bottom) {
                break;
            }
            RECT lineRect{content.left, y, content.right, y + Px(app, 20)};
            DrawTextLine(dc, line, lineRect, app.fontBody, kColorText,
                         DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
            y += Px(app, 22);
        }
    }

    const int footerLineHeight = Px(app, 18);
    const int footerHeight = Px(app, 12) + 3 * footerLineHeight;
    const int footerTop = content.bottom - footerHeight;
    if (y + Px(app, 8) < footerTop) {
        DrawHLine(dc, content.left, content.right, footerTop, app.penSeparator);
        int footerY = footerTop + Px(app, 8);
        const gmk::ModelInfo& info = app.model.info();
        const std::wstring modelLine = L"模型  " + Shorten(FileBaseName(app.modelPath), 24);
        const wchar_t* networkLines[2];
        wchar_t networkBuffer[128] = {};
        swprintf_s(networkBuffer, L"网络  %d 残差块 · %d 通道", info.blocks, info.channels);
        networkLines[0] = networkBuffer;
        std::wstring paramsLine = L"权重  " + WithThousands(app.model.weightCount());
        networkLines[1] = paramsLine.c_str();

        RECT modelRect{content.left, footerY, content.right, footerY + footerLineHeight};
        DrawTextLine(dc, modelLine, modelRect, app.fontSmall, kColorMuted,
                     DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
        footerY += footerLineHeight;
        RECT networkRect{content.left, footerY, content.right, footerY + footerLineHeight};
        DrawTextLine(dc, networkLines[0], networkRect, app.fontSmall, kColorMuted,
                     DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
        footerY += footerLineHeight;
        RECT paramsRect{content.left, footerY, content.right, footerY + footerLineHeight};
        DrawTextLine(dc, networkLines[1], paramsRect, app.fontSmall, kColorMuted,
                     DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);
    }

    RestoreDC(dc, saved);
}

void PaintBoard(const App& app, HDC dc) {
    const RECT board = app.boardRect;
    if (board.right <= board.left || board.bottom <= board.top) {
        return;
    }
    const int radius = Px(app, 14);
    const int shadowOffset = Px(app, 3);
    RECT shadow{board.left + shadowOffset, board.top + shadowOffset,
                board.right + shadowOffset, board.bottom + shadowOffset};
    FillRoundRect(dc, shadow, radius, app.brushBoardShadow, nullptr);
    FillRoundRect(dc, board, radius, app.brushBoard, app.penBoard);

    const int gridLeft = static_cast<int>(std::lround(app.gridLeft));
    const int gridTop = static_cast<int>(std::lround(app.gridTop));
    const int gridRight = static_cast<int>(std::lround(app.gridLeft + 14.0 * app.cellPx));
    const int gridBottom = static_cast<int>(std::lround(app.gridTop + 14.0 * app.cellPx));

    const HGDIOBJ oldGridPen = SelectObject(dc, app.penGrid);
    for (int i = 0; i < gmk::kBoardSize; ++i) {
        const int x = static_cast<int>(std::lround(app.gridLeft + i * app.cellPx));
        const int y = static_cast<int>(std::lround(app.gridTop + i * app.cellPx));
        MoveToEx(dc, x, gridTop, nullptr);
        LineTo(dc, x, gridBottom);
        MoveToEx(dc, gridLeft, y, nullptr);
        LineTo(dc, gridRight, y);
    }
    SelectObject(dc, oldGridPen);

    if (app.showCoords) {
        const int labelHeight = Px(app, 14);
        for (int i = 0; i < gmk::kBoardSize; ++i) {
            const int center = static_cast<int>(std::lround(app.gridLeft + i * app.cellPx));
            RECT topRect{center - Px(app, 12),
                         static_cast<int>(std::lround(board.top + app.padPx * 0.44 - labelHeight * 0.5)),
                         center + Px(app, 12),
                         static_cast<int>(std::lround(board.top + app.padPx * 0.44 + labelHeight * 0.5))};
            DrawTextLine(dc, std::to_wstring(i), topRect, app.fontCoord, kColorMuted,
                         DT_CENTER | DT_SINGLELINE | DT_VCENTER);
        }
        for (int i = 0; i < gmk::kBoardSize; ++i) {
            const int center = static_cast<int>(std::lround(app.gridTop + i * app.cellPx));
            RECT leftRect{board.left + Px(app, 2),
                          center - labelHeight / 2,
                          static_cast<int>(std::lround(app.gridLeft - app.cellPx * 0.42)),
                          center + (labelHeight + 1) / 2};
            DrawTextLine(dc, std::to_wstring(i), leftRect, app.fontCoord, kColorMuted,
                         DT_RIGHT | DT_SINGLELINE | DT_VCENTER);
        }
    }

    const int starRadius = std::max(2, static_cast<int>(std::lround(app.cellPx * 0.055)));
    const int stars[5][2] = {{3, 3}, {3, 11}, {11, 3}, {11, 11}, {7, 7}};
    for (const auto& star : stars) {
        const double x = app.gridLeft + star[1] * app.cellPx;
        const double y = app.gridTop + star[0] * app.cellPx;
        FillCircle(dc, x, y, starRadius, app.brushStar, nullptr);
    }

    const double stoneRadius = app.cellPx * 0.43;
    for (int action = 0; action < gmk::kCells; ++action) {
        const int stone = app.board.cell(action);
        if (stone == gmk::kEmpty) {
            continue;
        }
        const int row = action / gmk::kBoardSize;
        const int col = action % gmk::kBoardSize;
        const double centerX = app.gridLeft + col * app.cellPx;
        const double centerY = app.gridTop + row * app.cellPx;
        FillCircle(dc, centerX + app.cellPx * 0.055, centerY + app.cellPx * 0.075, stoneRadius,
                   app.brushPieceShadow, nullptr);
        if (stone == gmk::kBlack) {
            FillCircle(dc, centerX, centerY, stoneRadius, app.brushBlack, app.penPiece);
            FillCircle(dc, centerX - stoneRadius * 0.32, centerY - stoneRadius * 0.32,
                       stoneRadius * 0.22, app.brushHighlight, nullptr);
        } else {
            FillCircle(dc, centerX, centerY, stoneRadius, app.brushWhite, app.penPiece);
        }
    }

    if (app.board.last() >= 0) {
        const int action = app.board.last();
        const int row = action / gmk::kBoardSize;
        const int col = action % gmk::kBoardSize;
        const double centerX = app.gridLeft + col * app.cellPx;
        const double centerY = app.gridTop + row * app.cellPx;
        const int ringRadius = static_cast<int>(std::lround(stoneRadius + Px(app, 3)));
        const HGDIOBJ oldBrush = SelectObject(dc, GetStockObject(NULL_BRUSH));
        const HGDIOBJ oldPen = SelectObject(dc, app.penLast);
        Ellipse(dc, static_cast<int>(std::lround(centerX)) - ringRadius,
                static_cast<int>(std::lround(centerY)) - ringRadius,
                static_cast<int>(std::lround(centerX)) + ringRadius,
                static_cast<int>(std::lround(centerY)) + ringRadius);
        SelectObject(dc, oldPen);
        SelectObject(dc, oldBrush);
    }
}

void PaintScene(const App& app, HDC dc, const RECT& client) {
    FillRect(dc, &client, app.brushBackground);
    PaintBoard(app, dc);
    PaintSidebar(app, dc);
}

void InvalidateView(App& app, bool updateNow) {
    if (app.hwnd == nullptr) {
        return;
    }
    InvalidateRect(app.hwnd, nullptr, FALSE);
    if (updateNow) {
        UpdateWindow(app.hwnd);
    }
}

void ScheduleAi(App& app, UINT delayMs) {
    if (app.hwnd == nullptr || app.gameOver) {
        return;
    }
    if (app.aiTimerActive) {
        KillTimer(app.hwnd, kAiTimerId);
        app.aiTimerActive = false;
    }
    app.statusText = L"AI 思考中…";
    app.aiTimerActive = SetTimer(app.hwnd, kAiTimerId, delayMs, nullptr) != 0;
    InvalidateView(app, true);
}

void UpdateMenuChecks(App& app) {
    if (app.menu == nullptr) {
        return;
    }
    UINT id = ID_NEW_BLACK;
    if (app.mode == Mode::HumanWhite) {
        id = ID_NEW_WHITE;
    } else if (app.mode == Mode::AiVsAi) {
        id = ID_AI_VS_AI;
    }
    CheckMenuRadioItem(app.menu, ID_NEW_BLACK, ID_AI_VS_AI, id, MF_BYCOMMAND);
}

void StartNewGame(App& app, Mode mode) {
    if (app.aiTimerActive) {
        KillTimer(app.hwnd, kAiTimerId);
        app.aiTimerActive = false;
    }
    app.mode = mode;
    app.board.reset();
    app.gameOver = false;
    app.hasValue = false;
    app.lastValue = 0.0f;
    app.inferenceMs = 0.0;
    app.lastAiAction = -1;
    UpdateMenuChecks(app);

    const bool aiFirst = mode == Mode::HumanWhite || mode == Mode::AiVsAi;
    if (aiFirst) {
        ScheduleAi(app, 260);
    } else {
        app.statusText = L"你的回合（黑棋）";
        InvalidateView(app, true);
    }
}

void PerformAiMove(App& app) {
    if (app.hwnd == nullptr || app.gameOver || !IsAiTurn(app)) {
        return;
    }
    std::vector<float> logits(gmk::kCells, 0.0f);
    float value = 0.0f;
    const auto start = std::chrono::steady_clock::now();
    const int action = gmk::chooseAiMove(app.model, app.board, logits.data(), value);
    const auto end = std::chrono::steady_clock::now();
    app.inferenceMs = std::chrono::duration<double, std::milli>(end - start).count();

    if (action < 0) {
        app.gameOver = true;
        app.statusText = L"平局";
        app.hasValue = false;
        InvalidateView(app, true);
        return;
    }

    app.board.place(action);
    app.lastAiAction = action;
    app.hasValue = true;
    app.lastValue = value;

    if (app.board.terminal()) {
        app.gameOver = true;
        const int winner = app.board.winnerAfterLast();
        if (winner == 0) {
            app.statusText = L"平局";
        } else if (app.mode == Mode::AiVsAi) {
            app.statusText = winner == gmk::kBlack ? L"黑棋获胜" : L"白棋获胜";
        } else {
            app.statusText = winner == HumanColor(app) ? L"你赢了！" : L"AI 赢了！";
        }
        InvalidateView(app, true);
        return;
    }

    if (app.mode == Mode::AiVsAi) {
        ScheduleAi(app, 180);
        return;
    }
    app.statusText = app.board.player() == gmk::kBlack ? L"你的回合（黑棋）"
                                                       : L"你的回合（白棋）";
    InvalidateView(app, true);
}

void HandleHumanClick(App& app, int x, int y) {
    if (app.hwnd == nullptr || app.gameOver || app.aiTimerActive ||
        app.mode == Mode::AiVsAi || app.board.player() != HumanColor(app)) {
        return;
    }
    const RECT& board = app.boardRect;
    if (x < board.left || x >= board.right || y < board.top || y >= board.bottom) {
        return;
    }
    if (app.cellPx <= 0.0) {
        return;
    }
    const int col = static_cast<int>(std::lround((x - app.gridLeft) / app.cellPx));
    const int row = static_cast<int>(std::lround((y - app.gridTop) / app.cellPx));
    if (row < 0 || row >= gmk::kBoardSize || col < 0 || col >= gmk::kBoardSize) {
        return;
    }
    const int action = row * gmk::kBoardSize + col;
    if (!app.board.place(action)) {
        return;
    }
    app.hasValue = false;
    app.inferenceMs = 0.0;
    app.lastAiAction = -1;

    if (app.board.terminal()) {
        app.gameOver = true;
        const int winner = app.board.winnerAfterLast();
        app.statusText = winner == 0 ? L"平局" : L"你赢了！";
        InvalidateView(app, true);
        return;
    }
    ScheduleAi(app, 140);
}

HMENU BuildMenu() {
    HMENU bar = CreateMenu();
    HMENU game = CreatePopupMenu();
    HMENU help = CreatePopupMenu();
    if (bar == nullptr || game == nullptr || help == nullptr) {
        if (bar != nullptr) {
            DestroyMenu(bar);
        }
        if (game != nullptr) {
            DestroyMenu(game);
        }
        if (help != nullptr) {
            DestroyMenu(help);
        }
        return nullptr;
    }
    AppendMenuW(game, MF_STRING, ID_NEW_BLACK, L"新局 - 我执黑\tCtrl+B");
    AppendMenuW(game, MF_STRING, ID_NEW_WHITE, L"新局 - 我执白\tCtrl+W");
    AppendMenuW(game, MF_STRING, ID_AI_VS_AI, L"新局 - AI 对 AI\tCtrl+A");
    AppendMenuW(game, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(game, MF_STRING, ID_EXIT, L"退出\tAlt+F4");
    AppendMenuW(bar, MF_POPUP, reinterpret_cast<UINT_PTR>(game), L"游戏(&G)");

    AppendMenuW(help, MF_STRING, ID_ABOUT, L"关于(&A)");
    AppendMenuW(bar, MF_POPUP, reinterpret_cast<UINT_PTR>(help), L"帮助(&H)");
    return bar;
}

HACCEL BuildAccelerators() {
    ACCEL entries[3] = {
        {FVIRTKEY | FCONTROL, 'B', ID_NEW_BLACK},
        {FVIRTKEY | FCONTROL, 'W', ID_NEW_WHITE},
        {FVIRTKEY | FCONTROL, 'A', ID_AI_VS_AI},
    };
    return CreateAcceleratorTableW(entries, 3);
}

void ShowAbout(const App& app) {
    const gmk::ModelInfo& info = app.model.info();
    wchar_t network[128] = {};
    swprintf_s(network, L"网络：%d 个残差块，%d 通道", info.blocks, info.channels);
    const std::wstring text =
        L"五子棋 AI (CPU)\n\n"
        L"权重文件：" + FileBaseName(app.modelPath) + L"\n" +
        network + L"\n推理权重：" + WithThousands(app.model.weightCount()) + L"\n\n" +
        L"推理完全在 CPU 上运行，BatchNorm 已折叠进卷积层。\n"
        L"程序为 32/64 位原生 Win32 程序，静态链接 C++ 运行库，\n"
        L"只依赖 Windows 10 及以上系统自带的系统 DLL。\n\n"
        L"操作：点击交叉点落子；在「游戏」菜单中重新开局或切换 AI 对 AI。";
    MessageBoxW(app.hwnd, text.c_str(), L"关于 五子棋 AI (CPU)", MB_OK | MB_ICONINFORMATION);
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
    App* app = reinterpret_cast<App*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));

    if (message == WM_NCCREATE) {
        const auto* create = reinterpret_cast<CREATESTRUCTW*>(lParam);
        app = static_cast<App*>(create->lpCreateParams);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(app));
        if (app != nullptr) {
            app->hwnd = hwnd;
        }
        return DefWindowProcW(hwnd, message, wParam, lParam);
    }

    if (app == nullptr) {
        return DefWindowProcW(hwnd, message, wParam, lParam);
    }

    switch (message) {
        case WM_CREATE:
            app->hwnd = hwnd;
            return 0;

        case WM_GETMINMAXINFO: {
            auto* info = reinterpret_cast<MINMAXINFO*>(lParam);
            RECT rect{0, 0, Px(*app, 580), Px(*app, 430)};
            AdjustWindowRectEx(&rect, static_cast<DWORD>(GetWindowLongPtrW(hwnd, GWL_STYLE)),
                               TRUE, static_cast<DWORD>(GetWindowLongPtrW(hwnd, GWL_EXSTYLE)));
            info->ptMinTrackSize.x = rect.right - rect.left;
            info->ptMinTrackSize.y = rect.bottom - rect.top;
            return 0;
        }

        case WM_SIZE: {
            const int width = LOWORD(lParam);
            const int height = HIWORD(lParam);
            if (width <= 0 || height <= 0) {
                return 0;
            }
            ComputeLayout(*app, width, height);
            RebuildBackBuffer(*app, width, height);
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        }

        case WM_ERASEBKGND:
            return 1;

        case WM_PAINT: {
            PAINTSTRUCT paint{};
            HDC dc = BeginPaint(hwnd, &paint);
            RECT client{};
            GetClientRect(hwnd, &client);
            if (dc != nullptr) {
                if (app->bitmapDc != nullptr && app->bitmapWidth > 0 && app->bitmapHeight > 0) {
                    PaintScene(*app, app->bitmapDc, client);
                    BitBlt(dc, 0, 0, app->bitmapWidth, app->bitmapHeight, app->bitmapDc, 0, 0,
                           SRCCOPY);
                } else {
                    PaintScene(*app, dc, client);
                }
            }
            EndPaint(hwnd, &paint);
            return 0;
        }

        case WM_LBUTTONDOWN: {
            const int x = GET_X_LPARAM(lParam);
            const int y = GET_Y_LPARAM(lParam);
            HandleHumanClick(*app, x, y);
            return 0;
        }

        case WM_TIMER:
            if (wParam == kAiTimerId) {
                if (app->aiTimerActive) {
                    KillTimer(hwnd, kAiTimerId);
                    app->aiTimerActive = false;
                }
                if (!app->gameOver && IsAiTurn(*app)) {
                    PerformAiMove(*app);
                }
                return 0;
            }
            break;

        case WM_COMMAND:
            switch (LOWORD(wParam)) {
                case ID_NEW_BLACK:
                    StartNewGame(*app, Mode::HumanBlack);
                    return 0;
                case ID_NEW_WHITE:
                    StartNewGame(*app, Mode::HumanWhite);
                    return 0;
                case ID_AI_VS_AI:
                    StartNewGame(*app, Mode::AiVsAi);
                    return 0;
                case ID_ABOUT:
                    ShowAbout(*app);
                    return 0;
                case ID_EXIT:
                    DestroyWindow(hwnd);
                    return 0;
                default:
                    break;
            }
            break;

        case WM_CLOSE:
            DestroyWindow(hwnd);
            return 0;

        case WM_DESTROY:
            if (app->aiTimerActive) {
                KillTimer(hwnd, kAiTimerId);
                app->aiTimerActive = false;
            }
            PostQuitMessage(0);
            return 0;

        case WM_NCDESTROY:
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            break;

        default:
            break;
    }
    return DefWindowProcW(hwnd, message, wParam, lParam);
}

bool FileExists(const std::wstring& path) {
    const DWORD attributes = GetFileAttributesW(path.c_str());
    return attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

std::wstring WidenAscii(const std::string& text) {
    return std::wstring(text.begin(), text.end());
}

void ShowStartupError(const std::wstring& text) {
    MessageBoxW(nullptr, text.c_str(), L"五子棋 AI (CPU)", MB_OK | MB_ICONERROR);
}

}  // namespace

int WINAPI WinMain(HINSTANCE instance, HINSTANCE, LPSTR, int) {
    SetProcessDPIAware();

    App app;
    app.instance = instance;
    app.dpi = SystemDpi();
    app.modelPath = ChooseModelPath();

    if (!FileExists(app.modelPath)) {
        ShowStartupError(L"找不到模型文件：\n" + app.modelPath +
                         L"\n\n请把 Zuti-Gomoku1-easy-0.16m.gmk 放在 GomokuAI.exe 的同目录，\n"
                         L"或将模型路径作为第一个命令行参数传入。");
        return 1;
    }

    std::string error;
    if (!app.model.load(app.modelPath, error)) {
        ShowStartupError(L"模型文件加载失败：\n" + app.modelPath + L"\n\n" + WidenAscii(error));
        return 1;
    }

    InitGraphics(app);
    app.menu = BuildMenu();
    app.accelerators = BuildAccelerators();

    WNDCLASSEXW windowClass{};
    windowClass.cbSize = sizeof(windowClass);
    windowClass.style = CS_HREDRAW | CS_VREDRAW;
    windowClass.lpfnWndProc = WndProc;
    windowClass.hInstance = instance;
    windowClass.hIcon = LoadIconW(instance, MAKEINTRESOURCEW(IDI_APPICON));
    windowClass.hIconSm = windowClass.hIcon;
    windowClass.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    windowClass.hbrBackground = nullptr;
    windowClass.lpszClassName = kWndClass;
    if (windowClass.hIcon == nullptr) {
        windowClass.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
        windowClass.hIconSm = windowClass.hIcon;
    }
    if (RegisterClassExW(&windowClass) == 0) {
        ShowStartupError(L"窗口类注册失败。");
        DestroyBackBuffer(app);
        DestroyGraphics(app);
        if (app.accelerators != nullptr) {
            DestroyAcceleratorTable(app.accelerators);
        }
        return 1;
    }

    RECT windowRect{0, 0, Px(app, 760), Px(app, 560)};
    AdjustWindowRectEx(&windowRect, WS_OVERLAPPEDWINDOW, TRUE, 0);
    int windowWidth = windowRect.right - windowRect.left;
    int windowHeight = windowRect.bottom - windowRect.top;

    RECT workArea{};
    if (!SystemParametersInfoW(SPI_GETWORKAREA, 0, &workArea, 0)) {
        SetRect(&workArea, 0, 0, GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN));
    }
    const int workWidth = std::max(1, static_cast<int>(workArea.right - workArea.left));
    const int workHeight = std::max(1, static_cast<int>(workArea.bottom - workArea.top));
    windowWidth = std::min(windowWidth, std::max(1, workWidth - Px(app, 16)));
    windowHeight = std::min(windowHeight, std::max(1, workHeight - Px(app, 16)));
    const int windowX = workArea.left + (workWidth - windowWidth) / 2;
    const int windowY = workArea.top + (workHeight - windowHeight) / 2;

    const std::wstring title = L"五子棋 AI (CPU) - " + FileBaseName(app.modelPath);
    HWND hwnd = CreateWindowExW(0, kWndClass, title.c_str(), WS_OVERLAPPEDWINDOW, windowX,
                                windowY, windowWidth, windowHeight, nullptr, app.menu, instance,
                                &app);
    if (hwnd == nullptr) {
        ShowStartupError(L"主窗口创建失败。");
        DestroyBackBuffer(app);
        DestroyGraphics(app);
        if (app.accelerators != nullptr) {
            DestroyAcceleratorTable(app.accelerators);
        }
        return 1;
    }

    app.hwnd = hwnd;
    StartNewGame(app, Mode::HumanBlack);
    ShowWindow(hwnd, SW_SHOWNORMAL);
    UpdateWindow(hwnd);

    MSG message{};
    while (GetMessageW(&message, nullptr, 0, 0) > 0) {
        if (app.accelerators == nullptr ||
            !TranslateAcceleratorW(hwnd, app.accelerators, &message)) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }

    if (app.accelerators != nullptr) {
        DestroyAcceleratorTable(app.accelerators);
    }
    DestroyBackBuffer(app);
    DestroyGraphics(app);
    UnregisterClassW(kWndClass, instance);
    return static_cast<int>(message.wParam);
}
