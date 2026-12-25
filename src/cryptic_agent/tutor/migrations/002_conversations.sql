-- One conversation, many clues. A session saved before this becomes a conversation of its
-- own with the same id, so a page that remembers the session's id still finds its chat.

CREATE TABLE conversations (
    id text PRIMARY KEY,
    started_at timestamptz NOT NULL,
    last_used_at timestamptz NOT NULL,
    snapshot jsonb  -- what the model is reminded of; pruning empties it
);
INSERT INTO conversations (id, started_at, last_used_at, snapshot)
SELECT id, started_at, last_used_at,
       CASE WHEN snapshot IS NOT NULL
            THEN jsonb_build_object('history', coalesce(snapshot -> 'history', '[]'),
                                    'since', started_at) END
FROM sessions;

ALTER TABLE sessions ADD COLUMN conversation_id text REFERENCES conversations;
UPDATE sessions SET conversation_id = id;
ALTER TABLE sessions ALTER COLUMN conversation_id SET NOT NULL;
CREATE INDEX sessions_by_conversation ON sessions (conversation_id);

-- Events belong to the conversation, and to a session only while a clue is open.
ALTER TABLE session_events ADD COLUMN conversation_id text REFERENCES conversations;
ALTER TABLE session_events ADD COLUMN at timestamptz;
UPDATE session_events e SET conversation_id = s.conversation_id, at = s.last_used_at
FROM sessions s WHERE s.id = e.session_id;
ALTER TABLE session_events
    ALTER COLUMN conversation_id SET NOT NULL,
    ALTER COLUMN at SET NOT NULL,
    ALTER COLUMN session_id DROP NOT NULL,
    DROP CONSTRAINT session_events_session_id_seq_key,
    ADD UNIQUE (conversation_id, seq);
CREATE INDEX session_events_by_session ON session_events (session_id);
