//! Win32 window integration: Dark immersive titlebar (`DWMWA_USE_IMMERSIVE_DARK_MODE`),
//! seamless titlebar & window border tint (`DWMWA_CAPTION_COLOR`, `DWMWA_BORDER_COLOR`),
//! Windows 11 rounded corners (`DWMWA_WINDOW_CORNER_PREFERENCE = DWMWCP_ROUND`),
//! throttled process memory diagnostics, and cached physical monitor millimeter pitch for Light Table `1:1`.

use std::time::{Duration, Instant};
use parking_lot::Mutex;
use spk_contracts::theme::{AppearanceTheme, Rgba8, StudioPalette};

/// Converts sRGB [`Rgba8`] into Win32 `COLORREF` (`0x00BBGGRR`).
#[inline]
pub const fn rgba8_to_colorref(c: Rgba8) -> u32 {
    (c.0[0] as u32) | ((c.0[1] as u32) << 8) | ((c.0[2] as u32) << 16)
}

/// Applies Windows 11 dark/light DWM titlebar attributes, seamless caption/border color matching
/// `StudioPalette::background` (`#1A1D22` dark / `#E8EAED` light), and rounded window corners to
/// all top-level windows owned by the current thread.
pub fn apply_dwm_window_theme(theme: AppearanceTheme) {
    #[cfg(windows)]
    unsafe {
        use windows::core::BOOL;
        use windows::Win32::Foundation::{HWND, LPARAM};
        use windows::Win32::Graphics::Dwm::{
            DwmSetWindowAttribute, DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR,
            DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND,
        };
        use windows::Win32::System::Threading::GetCurrentThreadId;
        use windows::Win32::UI::WindowsAndMessaging::EnumThreadWindows;

        unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
            let is_dark = lparam.0 != 0;
            let use_dark: BOOL = BOOL::from(is_dark);
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                (&use_dark as *const BOOL).cast(),
                std::mem::size_of::<BOOL>() as u32,
            );
            let bg = if is_dark {
                StudioPalette::DARK.background
            } else {
                StudioPalette::LIGHT.background
            };
            let colorref = rgba8_to_colorref(bg);
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_CAPTION_COLOR,
                std::ptr::from_ref(&colorref).cast(),
                std::mem::size_of_val(&colorref) as u32,
            );
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_BORDER_COLOR,
                std::ptr::from_ref(&colorref).cast(),
                std::mem::size_of_val(&colorref) as u32,
            );
            let corner_pref = DWMWCP_ROUND;
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                std::ptr::from_ref(&corner_pref).cast(),
                std::mem::size_of_val(&corner_pref) as u32,
            );
            BOOL::from(true)
        }

        let dark_flag = match theme {
            AppearanceTheme::Dark | AppearanceTheme::System => 1isize,
            AppearanceTheme::Light => 0isize,
        };
        let tid = GetCurrentThreadId();
        let _ = EnumThreadWindows(tid, Some(enum_proc), LPARAM(dark_flag));
    }
    #[cfg(not(windows))]
    {
        let _ = theme;
    }
}

/// Queries the primary monitor's physical pixel pitch (pixels per millimeter) via Win32 GDI
/// (`HORZSIZE` / `HORZRES`) so Light Table's `1:1` mode renders 1.00 physical mm per virtual mm.
/// Cached for 2 seconds to avoid per-frame `GetDC(None)` / `ReleaseDC` DWM lock contention.
pub fn query_monitor_pixels_per_mm() -> f32 {
    static CACHED_PPMM: Mutex<Option<(Instant, f32)>> = Mutex::new(None);
    let now = Instant::now();
    if let Some((ts, val)) = *CACHED_PPMM.lock() {
        if now.saturating_duration_since(ts) < Duration::from_secs(2) {
            return val;
        }
    }

    let measured = {
        #[cfg(windows)]
        unsafe {
            use windows::Win32::Graphics::Gdi::{
                GetDC, GetDeviceCaps, ReleaseDC, HORZRES, HORZSIZE,
            };
            let mut out = 96.0 / 25.4;
            let hdc = GetDC(None);
            if !hdc.is_invalid() {
                let width_mm = GetDeviceCaps(Some(hdc), HORZSIZE);
                let width_px = GetDeviceCaps(Some(hdc), HORZRES);
                let _ = ReleaseDC(None, hdc);
                if width_mm > 50 && width_px > 320 {
                    let ppmm = (width_px as f32) / (width_mm as f32);
                    if (2.0..=20.0).contains(&ppmm) {
                        out = ppmm;
                    }
                }
            }
            out
        }
        #[cfg(not(windows))]
        {
            96.0 / 25.4
        }
    };

    *CACHED_PPMM.lock() = Some((now, measured));
    measured
}

/// Queries the current process working set RAM in MiB (`GetProcessMemoryInfo`),
/// throttled to 250 ms so 120 Hz Settings › Diagnostics redraws do not spam kernel syscalls.
pub fn query_working_set_mib() -> f64 {
    static CACHED_MIB: Mutex<Option<(Instant, f64)>> = Mutex::new(None);
    let now = Instant::now();
    if let Some((ts, val)) = *CACHED_MIB.lock() {
        if now.saturating_duration_since(ts) < Duration::from_millis(250) {
            return val;
        }
    }

    let mib = {
        #[cfg(windows)]
        unsafe {
            use windows::Win32::System::ProcessStatus::{
                GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
            };
            use windows::Win32::System::Threading::GetCurrentProcess;
            let mut pmc = PROCESS_MEMORY_COUNTERS {
                cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
                ..Default::default()
            };
            if GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb).is_ok() {
                (pmc.WorkingSetSize as f64) / (1024.0 * 1024.0)
            } else {
                0.0
            }
        }
        #[cfg(not(windows))]
        {
            0.0
        }
    };

    *CACHED_MIB.lock() = Some((now, mib));
    mib
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colorref_uses_win32_bgr_byte_order() {
        // Dark background #1A1D22 -> COLORREF 0x00221D1A
        assert_eq!(rgba8_to_colorref(StudioPalette::DARK.background), 0x0022_1D1A);
        // Light background #E8EAED -> COLORREF 0x00EDEAE8
        assert_eq!(rgba8_to_colorref(StudioPalette::LIGHT.background), 0x00ED_EAE8);
    }
}
