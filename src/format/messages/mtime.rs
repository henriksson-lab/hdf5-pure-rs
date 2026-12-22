//! Modification time messages: the old-style 0x000E message (ASCII
//! `YYYYMMDDhhmmss` UTC, `H5Omtime.c` `H5O__mtime_decode`) and the
//! new-style 0x0012 message (version 1, 32-bit seconds).

use crate::error::{Error, Result};

/// Size of the old-style message: 14 digits plus 2 reserved bytes.
pub const MTIME_OLD_SIZE: usize = 16;

/// Days since 1970-01-01 of a proleptic Gregorian date (month 1-12).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Decode an old-style modification time message to Unix seconds. Field
/// values out of range are normalised, as `timegm` does in libhdf5.
pub fn decode_mtime_old(data: &[u8]) -> Result<i64> {
    let digits = data
        .get(..MTIME_OLD_SIZE)
        .ok_or_else(|| Error::InvalidFormat("modification time message is truncated".into()))?;
    let digits = &digits[..14];
    if !digits.iter().all(u8::is_ascii_digit) {
        return Err(Error::InvalidFormat(
            "badly formatted modification time message".into(),
        ));
    }
    let field = |range: std::ops::Range<usize>| {
        digits[range]
            .iter()
            .fold(0i64, |acc, &digit| acc * 10 + i64::from(digit - b'0'))
    };
    let (year, month) = (field(0..4), field(4..6) - 1);
    let year = year + month.div_euclid(12);
    let month = month.rem_euclid(12) + 1;
    let days = days_from_civil(year, month, 1) + field(6..8) - 1;
    Ok(days * 86_400 + field(8..10) * 3_600 + field(10..12) * 60 + field(12..14))
}

/// Encode Unix seconds as an old-style modification time message.
pub fn encode_mtime_old(seconds: i64) -> Result<[u8; MTIME_OLD_SIZE]> {
    let days = seconds.div_euclid(86_400);
    let secs = seconds.rem_euclid(86_400);
    // civil_from_days
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    if !(0..=9999).contains(&year) {
        return Err(Error::InvalidFormat(format!(
            "modification time year {year} cannot be encoded"
        )));
    }
    let text = format!(
        "{year:04}{month:02}{day:02}{:02}{:02}{:02}",
        secs / 3_600,
        secs % 3_600 / 60,
        secs % 60
    );
    let mut out = [0u8; MTIME_OLD_SIZE];
    out[..14].copy_from_slice(text.as_bytes());
    Ok(out)
}

/// Decode a new-style modification time message to Unix seconds.
pub fn decode_mtime_new(data: &[u8]) -> Result<u32> {
    let bytes = data
        .get(..8)
        .ok_or_else(|| Error::InvalidFormat("new modification time message is truncated".into()))?;
    if bytes[0] != 1 {
        return Err(Error::InvalidFormat(format!(
            "new modification time message version {}",
            bytes[0]
        )));
    }
    Ok(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_style_mtime_round_trips() {
        let mut message = *b"20260102030405\0\0";
        assert_eq!(decode_mtime_old(&message).unwrap(), 1_767_323_045);
        assert_eq!(encode_mtime_old(1_767_323_045).unwrap(), message);
        assert_eq!(decode_mtime_old(b"19700101000000\0\0").unwrap(), 0);
        // timegm-style normalisation: month 13 is January of the next year.
        assert_eq!(
            decode_mtime_old(b"20251301000000\0\0").unwrap(),
            decode_mtime_old(b"20260101000000\0\0").unwrap()
        );
        message[3] = b'x';
        assert!(decode_mtime_old(&message).is_err());
        assert!(decode_mtime_old(b"2026010203040").is_err());
    }
}
