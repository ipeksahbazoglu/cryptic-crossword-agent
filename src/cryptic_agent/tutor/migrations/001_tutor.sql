-- The tutor's six tables (drawn in docs/tutor-flow.html). Never edit this file once it has
-- been applied: add 002_*.sql instead.

CREATE TABLE posts (  -- filled by the weekly update, not built yet
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    url text NOT NULL UNIQUE,
    published_at timestamptz NOT NULL,
    body text NOT NULL
);

CREATE TABLE clues (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    post_id bigint REFERENCES posts,  -- empty: built in, or typed by the user
    text text NOT NULL,
    text_key text NOT NULL,  -- the text without case, accents or punctuation
    enumeration text NOT NULL,
    answer text,
    explanation text,  -- the blogger's words, never shown
    UNIQUE (text_key, enumeration)
);

CREATE TABLE parses (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    clue_id bigint NOT NULL REFERENCES clues ON DELETE CASCADE,
    worksheet jsonb NOT NULL,
    made_by text NOT NULL CHECK (made_by IN ('builtin', 'blogger', 'solver', 'tutor')),
    status text NOT NULL CHECK (status IN ('known', 'pencilled', 'unsure'))
);
CREATE UNIQUE INDEX parses_once ON parses (clue_id, made_by, md5(worksheet::text));

CREATE TABLE clue_facts (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    parse_id bigint NOT NULL REFERENCES parses ON DELETE CASCADE,
    role text NOT NULL CHECK (role IN ('definition', 'indicator', 'fodder')),
    phrase text NOT NULL,
    value text NOT NULL,
    checked_by text NOT NULL CHECK (checked_by IN ('builtin', 'blogger', 'code', 'llm')),
    UNIQUE (parse_id, role, phrase, value)
);

CREATE TABLE sessions (
    id text PRIMARY KEY,
    clue_id bigint NOT NULL REFERENCES clues,
    parse_id bigint REFERENCES parses,  -- empty: nothing was found
    mode text NOT NULL CHECK (mode IN ('practice', 'own clue')),
    state text NOT NULL CHECK (state IN ('opened', 'playing', 'solved', 'revealed', 'left')),
    hints_used text[] NOT NULL DEFAULT '{}' CHECK (
        hints_used <@ ARRAY['definition', 'indicator', 'fodder', 'technique', 'blocks', 'letter']
    ),
    wrong_guesses integer NOT NULL DEFAULT 0 CHECK (wrong_guesses >= 0),
    started_at timestamptz NOT NULL,
    last_used_at timestamptz NOT NULL,
    snapshot jsonb  -- what resuming needs; it holds the chat, so pruning empties it
);
CREATE INDEX sessions_by_clue ON sessions (clue_id);
CREATE INDEX sessions_by_last_use ON sessions (last_used_at);

CREATE TABLE session_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id text NOT NULL REFERENCES sessions ON DELETE CASCADE,
    seq integer NOT NULL,
    kind text NOT NULL CHECK (kind IN ('message', 'tap', 'guess', 'tool', 'reveal')),
    payload jsonb NOT NULL,
    tokens integer,
    UNIQUE (session_id, seq)
);
