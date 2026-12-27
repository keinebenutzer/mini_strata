CREATE TABLE guertel_fakten (
    id INTEGER PRIMARY KEY,
    art TEXT,
    name TEXT,
    wert TEXT,
    quelle TEXT,
    CHECK (art IN ('familie', 'pin', 'rezept', 'version'))
);
