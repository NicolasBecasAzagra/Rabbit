// SPDX-License-Identifier: GPL-2.0-only
//! The real time clock of the PC (the CMOS), read once at boot.
//!
//! It gives the wall clock a point to start from: `clock_gettime(CLOCK_REALTIME)`
//! is the time of the RTC at boot plus the time since boot. A program that checks
//! when a certificate is valid needs it. A machine whose RTC says nothing
//! sensible (a year before 2020 or after 2100, as an unset or absent one does)
//! gives no wall clock, and the clock keeps counting from zero, as before.

use rabbit_arch::port;

const INDEX: u16 = 0x70;
const DATA: u16 = 0x71;

fn read(register: u8) -> u8 {
    port::outb(INDEX, register);
    port::inb(DATA)
}

/// `(second, minute, hour, day, month, year, century)` as the registers hold them.
fn registers() -> [u8; 7] {
    // Wait for the update in progress to end (register A, bit 7).
    for _ in 0..100_000 {
        if read(0x0a) & 0x80 == 0 {
            break;
        }
    }
    [
        read(0x00),
        read(0x02),
        read(0x04),
        read(0x07),
        read(0x08),
        read(0x09),
        read(0x32),
    ]
}

fn bcd(value: u8) -> u8 {
    (value & 0x0f) + (value >> 4) * 10
}

/// Days from 1970-01-01 to the civil date, by the algorithm of Howard Hinnant.
pub fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let month_index = (month + 9) % 12;
    let day_of_year = (153 * month_index + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// Seconds since 1970-01-01 of a civil date and time.
pub fn unix_seconds(year: i64, month: i64, day: i64, hour: i64, minute: i64, second: i64) -> i64 {
    days_from_civil(year, month, day) * 86_400 + hour * 3_600 + minute * 60 + second
}

/// The time of the RTC as seconds since 1970, or `None` when it is not a date
/// of this decade.
pub fn read_unix() -> Option<u64> {
    // Two reads that agree: the clock does not tick between them.
    let mut now = registers();
    for _ in 0..4 {
        let again = registers();
        if again == now {
            break;
        }
        now = again;
    }
    let status_b = read(0x0b);
    let binary = status_b & 0x04 != 0;
    let twenty_four = status_b & 0x02 != 0;
    let mut hour_raw = now[2];
    let pm = hour_raw & 0x80 != 0;
    hour_raw &= 0x7f;
    let convert = |value: u8| if binary { value } else { bcd(value) };
    let (second, minute, day, month) = (
        convert(now[0]),
        convert(now[1]),
        convert(now[3]),
        convert(now[4]),
    );
    let mut hour = convert(hour_raw);
    if !twenty_four {
        hour %= 12;
        if pm {
            hour += 12;
        }
    }
    let year_in_century = convert(now[5]);
    let century = convert(now[6]);
    let year = if (19..=21).contains(&century) {
        i64::from(century) * 100 + i64::from(year_in_century)
    } else {
        2000 + i64::from(year_in_century)
    };
    if !(2020..=2100).contains(&year) || month == 0 || month > 12 || day == 0 || day > 31 {
        return None;
    }
    let seconds = unix_seconds(
        year,
        i64::from(month),
        i64::from(day),
        i64::from(hour),
        i64::from(minute),
        i64::from(second),
    );
    u64::try_from(seconds).ok()
}
