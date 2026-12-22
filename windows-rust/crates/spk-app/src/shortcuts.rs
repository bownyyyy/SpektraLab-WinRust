//! Complete Capture One + Windows 11 Studio keyboard shortcut map (`spektralab_spec.md` §5.1).
//!
//! Enforces the strict typing suppression invariant: ALL plain-key shortcuts (`G`, `C`, `P`, `Y`,
//! `\`, `Space`, `,`, `.`, `0..5`, `-`, `*`, `+`, `M`, `Alt+M`, `B`, `E`, `[`, `]`, `Arrows`,
//! Light Table single keys) stand down whenever `ctx.wants_keyboard_input()` is `true`, while
//! `Escape` immediately surrenders text focus or dismisses the active tool/cover.

use egui::{Context, Key, Modifiers};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StudioShortcutAction {
    OpenSettings,
    OpenImport,
    OpenExport,
    Undo,
    Redo,
    OpenHistory,
    CopySettingsInstant,
    OpenCopySettingsSheet,
    PasteSettings,
    ResetSurface,
    SelectAll,
    SelectNone,
    InvertSelection,
    ToggleRightBrowser,
    ToggleLeftSidebar,
    LibraryTab1,
    LibraryTab2,
    LibraryTab3,
    FocusSearch,
    ToggleFullGrid,
    ToggleCrop,
    OpenLightTable,
    ToggleCompareSplit,
    ToggleSpaceOriginal,
    NewVariant,
    CloneVariant,
    SetRating(u8),
    SetColorRed,
    SetColorYellow,
    SetColorGreen,
    PrevPhoto,
    NextPhoto,
    FirstPhoto,
    LastPhoto,
    PrevLayer,
    NextLayer,
    NudgeWatermark { dx: f32, dy: f32 },
    ZoomFit,
    Zoom100,
    ZoomIn,
    ZoomOut,
    ToggleFullscreen,
    ToggleMaskOverlay,
    ToggleMaskAlone,
    PickBrushTool,
    PickEraserTool,
    BrushSmaller,
    BrushLarger,
    BrushSofter,
    BrushHarder,
    DeleteSelection,
    Escape,
    ConfirmEnter,
    // Light Table single-key ergonomics
    LightTableDragMode,
    LightTableClickMode,
    LightTableToggleLoupe,
    LightTableRotateCw,
    LightTableRotateCcw,
    LightTableToggleRail,
}

/// Evaluates keyboard events on `ctx` and returns the ordered list of triggered [`StudioShortcutAction`]s.
///
/// `watermark_selected` routes plain/Shift Arrow keys to `1 px` / `10 px` watermark nudging
/// (`PadDevelopPage.swift:517-568`), while `in_light_table` activates Light Table single-key tools.
pub fn collect_shortcut_actions(
    ctx: &Context,
    typing_override: Option<bool>,
    watermark_selected: bool,
    in_light_table: bool,
) -> Vec<StudioShortcutAction> {
    let typing = typing_override.unwrap_or_else(|| ctx.egui_wants_keyboard_input());
    let mut actions = Vec::new();

    ctx.input(|i| {
        for event in &i.events {
            let egui::Event::Key { key, pressed: true, modifiers, .. } = event else {
                if !typing && !i.modifiers.ctrl && !i.modifiers.command && !i.modifiers.alt {
                    if let egui::Event::Text(text) = event {
                        match text.as_str() {
                            "*" => actions.push(StudioShortcutAction::SetColorYellow),
                            "+" => actions.push(StudioShortcutAction::SetColorGreen),
                            _ => {}
                        }
                    }
                }
                continue;
            };
            // Each keystroke carries its own modifiers. Frame-wide OR would turn
            // an unmodified second key into a command when a frame is delayed.
            let key_pressed = |expected| *key == expected;
            let eff_mods = *modifiers;
            if key_pressed(Key::Escape) { actions.push(StudioShortcutAction::Escape); }
            if !typing && key_pressed(Key::Enter) { actions.push(StudioShortcutAction::ConfirmEnter); }
            let ctrl = eff_mods.ctrl || eff_mods.command;
            let shift = eff_mods.shift;
            let alt = eff_mods.alt;

            // 1. Ctrl / Ctrl+Shift / Ctrl+Alt global commands
            if ctrl && !alt && !shift && key_pressed(Key::Comma) {
                actions.push(StudioShortcutAction::OpenSettings);
            }
            if ctrl && shift && !alt && key_pressed(Key::I) {
                actions.push(StudioShortcutAction::OpenImport);
            }
            if (ctrl && shift && !alt && key_pressed(Key::D))
                || (ctrl && !shift && !alt && key_pressed(Key::E))
            {
                actions.push(StudioShortcutAction::OpenExport);
            }
            if ctrl && shift && !alt && key_pressed(Key::L) {
                actions.push(StudioShortcutAction::OpenLightTable);
            }
            if ctrl && alt && !shift && key_pressed(Key::H) {
                actions.push(StudioShortcutAction::OpenHistory);
            }
            if ctrl && alt && !shift && key_pressed(Key::Num0) {
                actions.push(StudioShortcutAction::LightTableToggleRail);
            }

            if !typing {
                if ctrl && !alt && !shift && key_pressed(Key::Z) {
                    actions.push(StudioShortcutAction::Undo);
                }
                if (ctrl && shift && !alt && key_pressed(Key::Z))
                    || (ctrl && !shift && !alt && key_pressed(Key::Y))
                {
                    actions.push(StudioShortcutAction::Redo);
                }
                if ctrl && !shift && !alt && key_pressed(Key::C) {
                    actions.push(StudioShortcutAction::CopySettingsInstant);
                }
                if ctrl && shift && !alt && key_pressed(Key::C) {
                    actions.push(StudioShortcutAction::OpenCopySettingsSheet);
                }
                if ctrl && !alt && key_pressed(Key::V) {
                    actions.push(StudioShortcutAction::PasteSettings);
                }
                if ctrl && !shift && !alt && key_pressed(Key::R) {
                    actions.push(StudioShortcutAction::ResetSurface);
                }
                if ctrl && !shift && !alt && key_pressed(Key::A) {
                    actions.push(StudioShortcutAction::SelectAll);
                }
                if (ctrl && shift && !alt && key_pressed(Key::A))
                    || (ctrl && !shift && !alt && key_pressed(Key::D))
                {
                    actions.push(StudioShortcutAction::SelectNone);
                }
                if ctrl && !shift && !alt && key_pressed(Key::I) {
                    actions.push(StudioShortcutAction::InvertSelection);
                }
            }

            if (ctrl && !shift && !alt && key_pressed(Key::B))
                || (ctrl && alt && !shift && key_pressed(Key::B))
            {
                actions.push(StudioShortcutAction::ToggleRightBrowser);
            }
            if ctrl && !shift && !alt && key_pressed(Key::T) {
                actions.push(StudioShortcutAction::ToggleLeftSidebar);
            }
            if ctrl && !shift && key_pressed(Key::Num1) {
                actions.push(StudioShortcutAction::LibraryTab1);
            }
            if ctrl && !shift && key_pressed(Key::Num2) {
                actions.push(StudioShortcutAction::LibraryTab2);
            }
            if ctrl && !shift && key_pressed(Key::Num3) {
                actions.push(StudioShortcutAction::LibraryTab3);
            }
            if ctrl && key_pressed(Key::F) {
                actions.push(StudioShortcutAction::FocusSearch);
            }
            if ctrl && !alt && (key_pressed(Key::Plus) || key_pressed(Key::Equals)) {
                actions.push(StudioShortcutAction::ZoomIn);
            }
            if ctrl && !alt && key_pressed(Key::Minus) {
                actions.push(StudioShortcutAction::ZoomOut);
            }
            if ctrl && !shift && !alt && key_pressed(Key::Num0) {
                actions.push(StudioShortcutAction::ZoomFit);
            }

            // Function keys
            if !typing && key_pressed(Key::F2) {
                actions.push(StudioShortcutAction::NewVariant);
            }
            if !typing && key_pressed(Key::F3) {
                actions.push(StudioShortcutAction::CloneVariant);
            }
            if key_pressed(Key::F11) {
                actions.push(StudioShortcutAction::ToggleFullscreen);
            }

            // 2. Plain & Shift/Alt single-key shortcuts — STRICTLY suppressed while typing!
            if typing {
                continue;
            }

            let no_ctrl: Modifiers = eff_mods;
            if no_ctrl.ctrl || no_ctrl.command {
                if key_pressed(Key::ArrowLeft) {
                    actions.push(StudioShortcutAction::PrevPhoto);
                }
                if key_pressed(Key::ArrowRight) {
                    actions.push(StudioShortcutAction::NextPhoto);
                }
                if key_pressed(Key::Home) {
                    actions.push(StudioShortcutAction::FirstPhoto);
                }
                if key_pressed(Key::End) {
                    actions.push(StudioShortcutAction::LastPhoto);
                }
                continue;
            }

            if in_light_table {
                if key_pressed(Key::D) || key_pressed(Key::H) {
                    actions.push(StudioShortcutAction::LightTableDragMode);
                }
                if key_pressed(Key::C) || key_pressed(Key::V) {
                    actions.push(StudioShortcutAction::LightTableClickMode);
                }
                if key_pressed(Key::L) || key_pressed(Key::P) {
                    actions.push(StudioShortcutAction::LightTableToggleLoupe);
                }
                if key_pressed(Key::R) {
                    if shift {
                        actions.push(StudioShortcutAction::LightTableRotateCcw);
                    } else {
                        actions.push(StudioShortcutAction::LightTableRotateCw);
                    }
                }
                if key_pressed(Key::Num0) || key_pressed(Key::Comma) {
                    actions.push(StudioShortcutAction::ZoomFit);
                }
                if key_pressed(Key::Num1) || key_pressed(Key::Period) {
                    actions.push(StudioShortcutAction::Zoom100);
                }
                continue;
            }

            if !alt && !shift {
                if key_pressed(Key::G) {
                    actions.push(StudioShortcutAction::ToggleFullGrid);
                }
                if key_pressed(Key::C) {
                    actions.push(StudioShortcutAction::ToggleCrop);
                }
                if key_pressed(Key::P) {
                    actions.push(StudioShortcutAction::OpenLightTable);
                }
                if key_pressed(Key::Y) || key_pressed(Key::Backslash) {
                    actions.push(StudioShortcutAction::ToggleCompareSplit);
                }
                if key_pressed(Key::Space) {
                    actions.push(StudioShortcutAction::ToggleSpaceOriginal);
                }
                if key_pressed(Key::F) {
                    actions.push(StudioShortcutAction::ToggleFullscreen);
                }
                if key_pressed(Key::Comma) {
                    actions.push(StudioShortcutAction::ZoomFit);
                }
                if key_pressed(Key::Period) {
                    actions.push(StudioShortcutAction::Zoom100);
                }
                if key_pressed(Key::M) {
                    actions.push(StudioShortcutAction::ToggleMaskOverlay);
                }
                if key_pressed(Key::B) {
                    actions.push(StudioShortcutAction::PickBrushTool);
                }
                if key_pressed(Key::E) {
                    actions.push(StudioShortcutAction::PickEraserTool);
                }
                if key_pressed(Key::OpenBracket) {
                    actions.push(StudioShortcutAction::BrushSmaller);
                }
                if key_pressed(Key::CloseBracket) {
                    actions.push(StudioShortcutAction::BrushLarger);
                }

                // Star ratings 0..5
                for (k, stars) in [
                    (Key::Num0, 0u8),
                    (Key::Num1, 1),
                    (Key::Num2, 2),
                    (Key::Num3, 3),
                    (Key::Num4, 4),
                    (Key::Num5, 5),
                ] {
                    if key_pressed(k) {
                        actions.push(StudioShortcutAction::SetRating(stars));
                    }
                }

                if key_pressed(Key::Minus) {
                    actions.push(StudioShortcutAction::SetColorRed);
                }
                if key_pressed(Key::Home) {
                    actions.push(StudioShortcutAction::FirstPhoto);
                }
                if key_pressed(Key::End) {
                    actions.push(StudioShortcutAction::LastPhoto);
                }
            }

            if alt && !shift && key_pressed(Key::M) {
                actions.push(StudioShortcutAction::ToggleMaskAlone);
            }
            if shift && !alt && key_pressed(Key::OpenBracket) {
                actions.push(StudioShortcutAction::BrushSofter);
            }
            if shift && !alt && key_pressed(Key::CloseBracket) {
                actions.push(StudioShortcutAction::BrushHarder);
            }
            if key_pressed(Key::Delete) || key_pressed(Key::Backspace) {
                actions.push(StudioShortcutAction::DeleteSelection);
            }

            // Arrow keys: Watermark 1px / 10px nudge when a Watermark row is selected;
            // otherwise Left/Right steps photo and Up/Down steps LayersPanel row!
            let step = if shift { 10.0 } else { 1.0 };
            if watermark_selected {
                if key_pressed(Key::ArrowLeft) {
                    actions.push(StudioShortcutAction::NudgeWatermark { dx: -step, dy: 0.0 });
                }
                if key_pressed(Key::ArrowRight) {
                    actions.push(StudioShortcutAction::NudgeWatermark { dx: step, dy: 0.0 });
                }
                if key_pressed(Key::ArrowUp) {
                    actions.push(StudioShortcutAction::NudgeWatermark { dx: 0.0, dy: -step });
                }
                if key_pressed(Key::ArrowDown) {
                    actions.push(StudioShortcutAction::NudgeWatermark { dx: 0.0, dy: step });
                }
            } else if !shift && !alt {
                if key_pressed(Key::ArrowLeft) {
                    actions.push(StudioShortcutAction::PrevPhoto);
                }
                if key_pressed(Key::ArrowRight) {
                    actions.push(StudioShortcutAction::NextPhoto);
                }
                if key_pressed(Key::ArrowUp) {
                    actions.push(StudioShortcutAction::PrevLayer);
                }
                if key_pressed(Key::ArrowDown) {
                    actions.push(StudioShortcutAction::NextLayer);
                }
            }
        }
    });

    actions
}
