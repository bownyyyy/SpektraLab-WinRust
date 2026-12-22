//! Panasonic RW2 sensor coordinates are not the upright preview coordinates.
//! rawler 0.8.0 overwrites its RW2 crop with the active area when both are available,
//! and RawImage::new initializes the orientation to Normal. Recover those two
//! independent values from the RAW root IFD, never the embedded JPEG or a filename.
use rawler::imgop::{Dim2, Point, Rect};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub(super) fn camera_geometry(path: &Path, raw: &rawler::RawImage) -> (Option<Rect>, u16) {
    let fallback = (
        raw.crop_area.or(raw.active_area),
        super::orientation_to_exif_code(raw.orientation),
    );
    if !path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("rw2") || e.eq_ignore_ascii_case("rwl"))
    {
        return fallback;
    }
    let Some(tags) = std::fs::File::open(path)
        .ok()
        .and_then(|f| read_primary_tags(&mut BufReader::new(f)))
    else {
        return fallback;
    };
    let inset = validated_inset(&tags[..4], raw.width, raw.height, raw.active_area);
    let orientation = tags[4].filter(|n| (1..=8).contains(n)).map(|n| n as u16);
    (inset.or(fallback.0), orientation.unwrap_or(fallback.1))
}

fn read_primary_tags<R: Read + Seek>(r: &mut R) -> Option<[Option<usize>; 5]> {
    let mut head = [0u8; 8];
    r.read_exact(&mut head).ok()?;
    let le = match &head[..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |b: &[u8]| {
        if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        }
    };
    let u32_at = |b: &[u8]| {
        let a = [b[0], b[1], b[2], b[3]];
        if le {
            u32::from_le_bytes(a)
        } else {
            u32::from_be_bytes(a)
        }
    };
    if u16_at(&head[2..]) != 0x55 {
        return None;
    }
    let pos = u32_at(&head[4..]);
    if pos < 8 {
        return None;
    }
    r.seek(SeekFrom::Start(pos.into())).ok()?;
    let mut two = [0; 2];
    r.read_exact(&mut two).ok()?;
    let count = u16_at(&two);
    if count > 4096 {
        return None;
    }
    let mut cells = [None; 5];
    let mut seen = [false; 5];
    let mut entry = [0; 12];
    for _ in 0..count {
        r.read_exact(&mut entry).ok()?;
        let id = match u16_at(&entry) {
            t @ 0x2f..=0x32 => usize::from(t - 0x2f),
            0x112 => 4,
            _ => continue,
        };
        // A malformed/duplicate crop field must not discard a valid orientation, or vice versa.
        if std::mem::replace(&mut seen[id], true) {
            cells[id] = None;
            continue;
        }
        if u32_at(&entry[4..]) != 1 {
            continue;
        }
        cells[id] = match u16_at(&entry[2..]) {
            3 => Some(u16_at(&entry[8..]) as usize),
            4 => Some(u32_at(&entry[8..]) as usize),
            _ => None,
        };
    }
    Some(cells)
}

fn validated_inset(
    cells: &[Option<usize>],
    width: usize,
    height: usize,
    active: Option<Rect>,
) -> Option<Rect> {
    let &[Some(top), Some(left), Some(bottom), Some(right)] = cells else {
        return None;
    };
    if right > width
        || bottom > height
        || right.checked_sub(left)? < 2
        || bottom.checked_sub(top)? < 2
    {
        return None;
    }
    if let Some(a) = active {
        if left < a.p.x
            || top < a.p.y
            || right > a.p.x.checked_add(a.d.w)?
            || bottom > a.p.y.checked_add(a.d.h)?
        {
            return None;
        }
    }
    Some(Rect::new(
        Point::new(left, top),
        Dim2::new(right - left, bottom - top),
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    fn packet(vals: &[(u16, u16)]) -> Vec<u8> {
        let mut b = b"II\x55\0\x08\0\0\0".to_vec();
        b.extend((vals.len() as u16).to_le_bytes());
        for (tag, v) in vals {
            b.extend(tag.to_le_bytes());
            b.extend(3u16.to_le_bytes());
            b.extend(1u32.to_le_bytes());
            b.extend(v.to_le_bytes());
            b.extend([0, 0]);
        }
        b
    }
    #[test]
    fn inset_is_absolute_inside_active_and_never_fabricated() {
        let a = Some(Rect::new(Point::new(12, 8), Dim2::new(5184, 3888)));
        let run = |tags: &[(u16, u16)]| {
            validated_inset(
                &read_primary_tags(&mut Cursor::new(packet(tags))).unwrap()[..4],
                5264,
                3904,
                a,
            )
        };
        let ok = [(47, 492), (48, 12), (49, 3412), (50, 5196)];
        let s = run(&ok).unwrap();
        assert_eq!((s.p.x, s.p.y, s.d.w, s.d.h), (12, 492, 5184, 2920));
        assert!(run(&ok[..3]).is_none());
        for bad in [
            [(47, 4), ok[1], ok[2], ok[3]],
            [ok[0], (48, 65535), ok[2], ok[3]],
            [ok[0], ok[1], ok[2], (50, 5300)],
            [ok[0], ok[1], ok[2], ok[2]],
        ] {
            assert!(run(&bad).is_none());
        }
        let duplicate = [(274, 6), ok[0], ok[1], ok[2], ok[3], ok[0], ok[0]];
        let tags = read_primary_tags(&mut Cursor::new(packet(&duplicate))).unwrap();
        assert_eq!(tags[4], Some(6));
        assert!(validated_inset(&tags[..4], 5264, 3904, a).is_none());
    }
}
