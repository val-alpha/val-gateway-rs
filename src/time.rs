use chrono::{Duration, NaiveDate, Utc};

/// Current UTC date in the storage format used by usage periods.
pub fn today() -> String {
    Utc::now().format("%Y-%m-%d").to_string()
}

/// Current UTC month in the storage format used by usage periods.
pub fn month() -> String {
    Utc::now().format("%Y-%m").to_string()
}

/// Current UTC timestamp in the same format as SQLite datetime('now').
pub fn timestamp() -> String {
    Utc::now().format("%Y-%m-%d %H:%M:%S").to_string()
}

/// UTC date a number of days before today.
pub fn days_ago(days: i64) -> String {
    (Utc::now() - Duration::days(days))
        .format("%Y-%m-%d")
        .to_string()
}

/// Accept only an ISO calendar date, returning the canonical representation.
pub fn normalize_date(value: &str) -> Option<String> {
    NaiveDate::parse_from_str(value.trim(), "%Y-%m-%d")
        .ok()
        .map(|date| date.format("%Y-%m-%d").to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn date_validation_is_strict() {
        assert_eq!(normalize_date("2026-01-02"), Some("2026-01-02".to_string()));
        assert_eq!(normalize_date("2026-02-30"), None);
        assert_eq!(normalize_date("01/02/2026"), None);
    }

    #[test]
    fn relative_dates_use_utc_calendar_days() {
        let expected = (Utc::now() - Duration::days(6))
            .format("%Y-%m-%d")
            .to_string();
        assert_eq!(days_ago(6), expected);
    }
}
