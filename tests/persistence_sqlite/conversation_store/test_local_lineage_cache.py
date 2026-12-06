"""The SQLite backend's session listings and counts scan reset receipts once while the store is unchanged, and a
read-only open of a legacy database reads its lineage projection without a schema change."""
import json
import random
import sqlite3

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.local import (
    LOCAL_LINEAGE_LEN_EXPR,
    POLICY_PREFIX,
    _cached_local_lineage_index,
    local_lineage_index,
)
from persistence.sqlite.conversation._store.sessions import (
    create_session,
    list_sessions_rich,
    session_count,
    session_count_by_source,
)


@pytest.fixture
def db(tmp_path):
    database = StoreHolder(tmp_path / 'state.db')
    create_session(database, 'owner', source='cli')
    create_session(database, 'head', source='cli')
    assert database._conn is not None
    database._conn.execute("UPDATE sessions SET end_reason='session_reset' WHERE id='owner'")
    database._conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)', (
        POLICY_PREFIX + 'owner', json.dumps({'session_id': 'owner', 'lineage': ['owner', 'head']})))
    database._conn.commit()
    yield database
    database.close()


def _receipt_scans(statements):
    return [sql for sql in statements if 'FROM state_meta' in sql and 'GLOB' in sql and POLICY_PREFIX in sql]


def test_unchanged_session_lists_and_counts_scan_receipts_once(db):
    statements = []
    with db._read_ctx() as conn:
        conn.set_trace_callback(statements.append)
    for _ in range(5):
        rows = list_sessions_rich(db, limit=10)
        assert [row['id'] for row in rows] == ['head']
        assert set(rows[0]['_lineage_ids']) == {'owner', 'head'}
        assert session_count(db, exclude_children=True) == 1
        assert session_count_by_source(db, exclude_children=True) == {'cli': 1}
    assert len(_receipt_scans(statements)) == 1


def test_read_only_legacy_database_needs_no_schema_change(tmp_path):
    path = tmp_path / 'legacy.db'
    conn = sqlite3.connect(path)
    conn.executescript('CREATE TABLE sessions(id TEXT PRIMARY KEY,end_reason TEXT);'
                       'CREATE TABLE state_meta(key TEXT PRIMARY KEY,value TEXT);')
    conn.executemany('INSERT INTO sessions VALUES(?,?)', [('old', 'session_reset'), ('new', None)])
    conn.execute('INSERT INTO state_meta VALUES(?,?)', (
        POLICY_PREFIX + 'old', json.dumps({'session_id': 'old', 'lineage': ['old', 'new']})))
    conn.commit()
    conn.close()
    before = path.read_bytes()
    db = StoreHolder(path, read_only=True)
    try:
        with db._read_ctx() as reader:
            expected = ({'old'}, {'new': ('old', ['old', 'new'])})
            assert _cached_local_lineage_index(db, reader) == expected
            assert _cached_local_lineage_index(db, reader) == expected
    finally:
        db.close()
    assert path.read_bytes() == before


def test_local_lineage_lookup_is_served_by_the_expression_index(db):
    """The projection must seek idx_state_meta_local_lineage instead of scanning every receipt."""
    conn = db._conn
    assert conn is not None
    indexes = {row[1] for row in conn.execute("PRAGMA index_list('state_meta')")}
    assert 'idx_state_meta_local_lineage' in indexes
    # Enough rows that the planner's choice reflects the query shape, not a tiny table.
    conn.executemany(
        'INSERT INTO state_meta(key, value) VALUES(?, ?)',
        ((POLICY_PREFIX + f'plain-{i}', json.dumps({
            'session_id': f'plain-{i}', 'lineage': [f'plain-{i}'],
        })) for i in range(200)),
    )
    conn.commit()
    plan = ' | '.join(row[-1] for row in conn.execute(
        f'EXPLAIN QUERY PLAN SELECT value FROM state_meta WHERE {LOCAL_LINEAGE_LEN_EXPR} > 1'
    ))
    assert 'USING INDEX idx_state_meta_local_lineage' in plan, plan
    assert 'SCAN' not in plan, plan


def test_indexed_predicate_matches_the_receipt_scan_it_replaced(db):
    """Rows and answers must stay identical to the old key-range + JSON predicate (#152507)."""
    conn = db._conn
    assert conn is not None
    receipts = {
        'two': {'session_id': 'two', 'lineage': ['two', 'three']},
        'three': {'session_id': 'three', 'lineage': ['three', 'four', 'five']},
        'one': {'session_id': 'one', 'lineage': ['one']},
        'empty': {'session_id': 'empty'},
    }
    conn.executemany(
        'INSERT INTO state_meta(key, value) VALUES(?, ?)',
        ((POLICY_PREFIX + name, json.dumps(body)) for name, body in receipts.items()),
    )
    conn.execute('INSERT INTO state_meta(key, value) VALUES(?, ?)', (POLICY_PREFIX + 'broken', '{not json'))
    conn.execute(
        'INSERT INTO state_meta(key, value) VALUES(?, ?)',
        ('gateway.api.binding.v1:x', json.dumps({'lineage': ['a', 'b']})),
    )
    conn.commit()
    indexed = sorted(row[0] for row in conn.execute(
        f'SELECT key FROM state_meta WHERE {LOCAL_LINEAGE_LEN_EXPR} > 1'
    ))
    scanned = sorted(row[0] for row in conn.execute(
        "SELECT key FROM state_meta NOT INDEXED WHERE key GLOB ? AND json_valid(value) "
        "AND json_array_length(value, '$.lineage') > 1",
        (POLICY_PREFIX + '*',),
    ))
    assert indexed == scanned
    assert indexed == [POLICY_PREFIX + name for name in ('owner', 'three', 'two')]


def test_writable_open_recreates_the_index_on_an_existing_store(tmp_path):
    """An older store gains the index on open, and repeated opens do not fail (#152507)."""
    path = tmp_path / 'state.db'
    db = StoreHolder(path)
    try:
        create_session(db, 'owner', source='cli')
        create_session(db, 'head', source='cli')
        assert db._conn is not None
        db._conn.execute("UPDATE sessions SET end_reason='session_reset' WHERE id='owner'")
        db._conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)', (
            POLICY_PREFIX + 'owner', json.dumps({'session_id': 'owner', 'lineage': ['owner', 'head']})))
        db._conn.commit()
    finally:
        db.close()
    raw = sqlite3.connect(path)
    raw.execute('DROP INDEX idx_state_meta_local_lineage')
    raw.commit()
    raw.close()
    for _ in range(2):
        db = StoreHolder(path)
        try:
            assert db._conn is not None
            indexes = {row[1] for row in db._conn.execute("PRAGMA index_list('state_meta')")}
            assert 'idx_state_meta_local_lineage' in indexes
            with db._read_ctx() as reader:
                assert _cached_local_lineage_index(db, reader) == (
                    {'owner'}, {'head': ('owner', ['owner', 'head'])})
        finally:
            db.close()


def test_local_lineage_work_does_not_scale_with_single_segment_receipts(db):
    """Uncached lookups must not parse every unrelated policy snapshot (#152507, #155093)."""
    conn = db._conn
    assert conn is not None

    def lookup_work():
        steps = 0

        def tick():
            nonlocal steps
            steps += 1
            return 0

        conn.set_progress_handler(tick, 1)
        try:
            result = local_lineage_index(conn)
        finally:
            conn.set_progress_handler(None, 0)
        return steps, result

    before_steps, before = lookup_work()
    assert before == ({'owner'}, {'head': ('owner', ['owner', 'head'])})
    config = 'x' * 4096
    conn.executemany(
        'INSERT INTO state_meta(key, value) VALUES(?, ?)',
        ((POLICY_PREFIX + f'ordinary-{i}', json.dumps({
            'session_id': f'ordinary-{i}', 'lineage': [f'ordinary-{i}'],
            'policy': {'config_json': config},
        })) for i in range(400)),
    )
    conn.commit()

    after_steps, after = lookup_work()
    assert after == before
    # SQLite VM steps, not elapsed time: an index seek stays bounded as the
    # store accumulates receipts without resets; the old JSON scan is O(rows).
    assert after_steps - before_steps < 100, (before_steps, after_steps)


END_REASONS = [None, 'session_reset', 'compression', 'idle', 'user']


def _reference_local_lineage_index(conn):
    """Verbatim copy of the pre-rewrite local_lineage_index, kept as the identity oracle: the
    rewritten projection must return exactly this (superseded, heads) on every corpus shape."""
    superseded, heads = set(), {}
    rows = conn.execute(
        f"SELECT value FROM state_meta WHERE {LOCAL_LINEAGE_LEN_EXPR} > 1"
    ).fetchall()
    for (raw,) in rows:
        receipt = json.loads(raw)
        owner, lineage = receipt.get('session_id'), receipt.get('lineage')
        if not isinstance(owner, str) or not all(isinstance(sid, str) for sid in lineage):
            continue
        marks = ','.join('?' * len(lineage))
        ended = dict(conn.execute(f'SELECT id,end_reason FROM sessions WHERE id IN ({marks})', lineage).fetchall())
        starts = [sid for i, sid in enumerate(lineage) if i == 0 or ended.get(lineage[i - 1]) == 'session_reset']
        superseded.update(starts[:-1])
        heads[starts[-1]] = (owner, lineage)
    return superseded, heads


def _seed_lineage_corpus(conn, seed):
    """Fixed-seed receipt corpus over every contract shape: valid single- and multi-segment
    lineages with and without session_reset marks, ids missing from sessions, duplicated ids,
    broken JSON, non-array lineages, non-string elements and owners, four receipts sharing one
    head, single-segment snapshots, and foreign-prefix rows the scan must skip. Receipts go in
    in seeded shuffle order so rowid order does not coincide with scan order."""
    rng = random.Random(seed)
    # H stays absent from sessions on purpose; 'a'/'b' only exist for receipts that must be skipped whole.
    session_rows = {'a': 'session_reset', 'b': None, 'g1': 'session_reset', 'g2': 'session_reset',
                    'b1': 'session_reset', 'a1': None, 'q1': None}
    receipts = []
    for i in range(24):
        length = rng.randint(2, 6)
        lineage = [f's{i}-{k}' for k in range(length)]
        if rng.random() < 0.25:
            lineage[-1] = lineage[0]
        for sid in dict.fromkeys(lineage):
            if sid not in session_rows and rng.random() < 0.75:
                session_rows[sid] = rng.choice(END_REASONS)
        owner = lineage[0] if rng.random() < 0.7 else f'owner-{i}'
        receipts.append((f'ok-{i}', {'session_id': owner, 'lineage': lineage,
                                     'policy': {'blob': 'x' * rng.randint(64, 512)}}))
    receipts.extend([
        ('head-long', {'session_id': 'ho-long', 'lineage': ['q1', 'g1', 'g2', 'H']}),
        ('head-mid-b', {'session_id': 'ho-b', 'lineage': ['g1', 'b1', 'H']}),
        ('head-short', {'session_id': 'ho-short', 'lineage': ['g1', 'H']}),
        ('head-mid-a', {'session_id': 'ho-a', 'lineage': ['a1', 'g2', 'H']}),
    ])
    receipts.extend([
        ('odd-broken', None),
        ('odd-lineage-str', {'session_id': 'x', 'lineage': 'nl'}),
        ('odd-lineage-num', {'session_id': 'x', 'lineage': 7}),
        ('odd-lineage-obj', {'session_id': 'x', 'lineage': {'a': 1}}),
        ('odd-lineage-null', {'session_id': 'x', 'lineage': None}),
        ('odd-no-lineage', {'session_id': 'x'}),
        ('odd-one', {'session_id': 'x', 'lineage': ['one']}),
        ('odd-empty', {'session_id': 'x', 'lineage': []}),
        ('odd-nums', {'session_id': 'x', 'lineage': [1, 2]}),
        ('odd-bools', {'session_id': 'x', 'lineage': [True, None]}),
        ('odd-mixed', {'session_id': 'x', 'lineage': ['a', 3]}),
        ('odd-null-el', {'session_id': 'x', 'lineage': ['a', None]}),
        ('odd-nested', {'session_id': 'x', 'lineage': ['a', ['b']]}),
        ('odd-el-obj', {'session_id': 'x', 'lineage': ['a', {'b': 1}]}),
        ('odd-float', {'session_id': 'x', 'lineage': ['a', 1.5]}),
        ('odd-no-owner', {'lineage': ['a', 'b']}),
        ('odd-owner-null', {'session_id': None, 'lineage': ['a', 'b']}),
        ('odd-owner-num', {'session_id': 12, 'lineage': ['a', 'b']}),
        ('odd-owner-bool', {'session_id': True, 'lineage': ['a', 'b']}),
        ('odd-owner-arr', {'session_id': ['x'], 'lineage': ['a', 'b']}),
        ('odd-owner-obj', {'session_id': {'x': 1}, 'lineage': ['a', 'b']}),
    ])
    for i in range(240):
        receipts.append((f'plain-{i}', {'session_id': f'p{i}', 'lineage': [f'p{i}'],
                                        'policy': {'blob': 'x' * 256}}))
    receipts.append((f'uniあ-{seed}', {'session_id': 'uni', 'lineage': ['s0-0', 's0-1']}))
    rng.shuffle(receipts)
    for sid, reason in session_rows.items():
        conn.execute('INSERT INTO sessions(id, source, started_at) VALUES(?, ?, ?)', (sid, 'cli', 1.0))
        if reason is not None:
            conn.execute('UPDATE sessions SET end_reason=? WHERE id=?', (reason, sid))
    for name, body in receipts:
        raw = '{not json' if body is None else json.dumps(body)
        conn.execute('INSERT INTO state_meta(key, value) VALUES(?, ?)', (POLICY_PREFIX + name, raw))
    conn.execute('INSERT INTO state_meta(key, value) VALUES(?, ?)',
                 (POLICY_PREFIX + 'odd-null-value', None))
    conn.execute("INSERT INTO state_meta(key, value) VALUES(?, ?)",
                 ('gateway.api.binding.v1:b', json.dumps({'lineage': ['ba', 'bb']})))
    conn.execute("INSERT INTO state_meta(key, value) VALUES(?, ?)",
                 ('gateway.other.v1:c', json.dumps({'session_id': 'c', 'lineage': ['ca', 'cb']})))


def _index_scan_plan(conn):
    plan = ' | '.join(row[-1] for row in conn.execute(
        f'EXPLAIN QUERY PLAN SELECT value FROM state_meta WHERE {LOCAL_LINEAGE_LEN_EXPR} > 1'))
    assert 'USING INDEX idx_state_meta_local_lineage' in plan and 'SCAN' not in plan, plan


@pytest.mark.parametrize('seed', [7, 1337, 90210])
def test_local_lineage_index_matches_the_previous_implementation(tmp_path, seed):
    database = StoreHolder(tmp_path / 'state.db')
    try:
        conn = database._conn
        _seed_lineage_corpus(conn, seed)
        conn.commit()
        # The scan's row order is expression-index order; the plan pin keeps that premise explicit.
        _index_scan_plan(conn)
        assert local_lineage_index(conn) == _reference_local_lineage_index(conn)
    finally:
        database.close()


def test_same_head_receipts_overwrite_in_the_previous_scan_order(tmp_path):
    database = StoreHolder(tmp_path / 'state.db')
    try:
        conn = database._conn
        # Bulk rows keep the planner on the expression index at this small scale, like the plan test above.
        conn.executemany(
            'INSERT INTO state_meta(key, value) VALUES(?, ?)',
            ((POLICY_PREFIX + f'plain-{i}', json.dumps({'session_id': f'p{i}', 'lineage': [f'p{i}']}))
             for i in range(240)),
        )
        for sid, reason in [('a1', None), ('q1', None), ('g1', 'session_reset'),
                            ('g2', 'session_reset'), ('b1', 'session_reset')]:
            conn.execute('INSERT INTO sessions(id, source, started_at) VALUES(?, ?, ?)', (sid, 'cli', 1.0))
            if reason is not None:
                conn.execute('UPDATE sessions SET end_reason=? WHERE id=?', (reason, sid))
        for name, body in [  # longest lineage inserted first: rowid order and (length, rowid) scan order disagree
            ('head-long', {'session_id': 'ho-long', 'lineage': ['q1', 'g1', 'g2', 'H']}),
            ('head-mid-b', {'session_id': 'ho-b', 'lineage': ['g1', 'b1', 'H']}),
            ('head-short', {'session_id': 'ho-short', 'lineage': ['g1', 'H']}),
            ('head-mid-a', {'session_id': 'ho-a', 'lineage': ['a1', 'g2', 'H']}),
        ]:
            conn.execute('INSERT INTO state_meta(key, value) VALUES(?, ?)',
                         (POLICY_PREFIX + name, json.dumps(body)))
        conn.commit()
        _index_scan_plan(conn)
        expected_superseded, expected_heads = _reference_local_lineage_index(conn)
        superseded, heads = local_lineage_index(conn)
        assert heads['H'] == ('ho-long', ['q1', 'g1', 'g2', 'H'])
        assert heads == expected_heads
        assert superseded == expected_superseded
    finally:
        database.close()


def test_local_lineage_index_statement_count_does_not_scale_with_receipts(tmp_path):
    counts = {}
    for size in (5, 200):
        database = StoreHolder(tmp_path / f'state-{size}.db')
        try:
            conn = database._conn
            conn.executemany(
                'INSERT INTO state_meta(key, value) VALUES(?, ?)',
                ((POLICY_PREFIX + f'r{i}', json.dumps({'session_id': f'o{i}', 'lineage': [f's{i}a', f's{i}b']}))
                 for i in range(size)),
            )
            conn.commit()
            statements = []
            conn.set_trace_callback(statements.append)
            try:
                local_lineage_index(conn)
            finally:
                conn.set_trace_callback(None)
            counts[size] = len(statements)
        finally:
            database.close()
    assert counts[5] == counts[200], counts
    assert counts[5] <= 3, counts


@pytest.mark.parametrize('receipts, ids', [(5, 10), (200, 10), (5, 1000), (200, 1000)])
def test_local_lineage_index_fetches_a_constant_number_of_rows(tmp_path, receipts, ids):
    """Rows fetched into Python — not statements or elapsed time — are what stalls the projection
    behind busy threads, because every fetched row pays one GIL drop around sqlite3_step. The
    projection must deliver a constant handful of rows whatever the receipt count or lineage size."""
    database = StoreHolder(tmp_path / 'state.db')
    try:
        conn = database._conn
        conn.executemany(
            'INSERT INTO sessions(id, source, started_at) VALUES(?, ?, ?)',
            ((f's{k}', 'cli', 1.0) for k in range(ids)),
        )
        conn.execute("UPDATE sessions SET end_reason='session_reset' WHERE id='s0'")
        conn.executemany(
            'INSERT INTO state_meta(key, value) VALUES(?, ?)',
            ((POLICY_PREFIX + f'r{i}', json.dumps({'session_id': f'owner-{i}',
                                                   'lineage': [f's{k}' for k in range(ids)]}))
             for i in range(receipts)),
        )
        conn.commit()
        fetched = [0]
        original = conn.row_factory

        def counting(cursor, row):
            fetched[0] += 1
            return original(cursor, row) if original else row

        conn.row_factory = counting
        try:
            superseded, heads = local_lineage_index(conn)
        finally:
            conn.row_factory = original
        assert fetched[0] <= 4, (receipts, ids, fetched[0])
        assert superseded == {'s0'}, superseded
        assert heads == {'s1': (f'owner-{receipts - 1}', [f's{k}' for k in range(ids)])}, heads
    finally:
        database.close()


def test_local_lineage_index_scans_receipts_through_the_expression_index(tmp_path):
    """The rewritten projection keeps the indexed receipt seek and batches end_reasons in one statement."""
    database = StoreHolder(tmp_path / 'state.db')
    try:
        conn = database._conn
        conn.executemany(
            'INSERT INTO state_meta(key, value) VALUES(?, ?)',
            ((POLICY_PREFIX + f'plain-{i}', json.dumps({'session_id': f'p{i}', 'lineage': [f'p{i}']}))
             for i in range(240)),
        )
        conn.commit()
        statements = []
        conn.set_trace_callback(statements.append)
        try:
            local_lineage_index(conn)
        finally:
            conn.set_trace_callback(None)
        assert len(statements) == 2, statements
        assert 'json_each' in statements[1], statements[1]
        plan = ' | '.join(row[-1] for row in conn.execute('EXPLAIN QUERY PLAN ' + statements[0]))
        assert 'USING INDEX idx_state_meta_local_lineage' in plan and 'SCAN state_meta' not in plan, plan
    finally:
        database.close()
