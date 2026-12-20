from flatbuffers import (
    write_u8, write_u16_le, write_u32_le, write_i32_le,
    write_i64_le, write_u64_le, write_f32_le, write_f64_le,
    read_u8, read_u16_le, read_u32_le, read_i32_le,
    read_i64_le, read_u64_le, read_f32_le, read_f64_le,
    padding_to,
    FieldLoc, FlatBufferBuilder, FlatBuffersReader,
)


# ============================================================================
# Test helpers
# ============================================================================


def assert_eq_u8(actual: UInt8, expected: UInt8, msg: String = "") raises:
    if actual != expected:
        var m = "expected " + String(expected) + " got " + String(actual)
        if msg.byte_length() > 0:
            m = msg + ": " + String(m)
        raise Error(m)


def assert_eq_u16(actual: UInt16, expected: UInt16, msg: String = "") raises:
    if actual != expected:
        var m = "expected " + String(expected) + " got " + String(actual)
        if msg.byte_length() > 0:
            m = msg + ": " + String(m)
        raise Error(m)


def assert_eq_u32(actual: UInt32, expected: UInt32, msg: String = "") raises:
    if actual != expected:
        var m = "expected " + String(expected) + " got " + String(actual)
        if msg.byte_length() > 0:
            m = msg + ": " + String(m)
        raise Error(m)


def assert_eq_i32(actual: Int32, expected: Int32, msg: String = "") raises:
    if actual != expected:
        var m = "expected " + String(expected) + " got " + String(actual)
        if msg.byte_length() > 0:
            m = msg + ": " + String(m)
        raise Error(m)


def assert_eq_u64(actual: UInt64, expected: UInt64, msg: String = "") raises:
    if actual != expected:
        var m = "expected " + String(expected) + " got " + String(actual)
        if msg.byte_length() > 0:
            m = msg + ": " + String(m)
        raise Error(m)


def assert_eq_int(actual: Int, expected: Int, msg: String = "") raises:
    if actual != expected:
        var m = "expected " + String(expected) + " got " + String(actual)
        if msg.byte_length() > 0:
            m = msg + ": " + String(m)
        raise Error(m)


def assert_true(cond: Bool, msg: String = "") raises:
    if not cond:
        if msg.byte_length() > 0:
            raise Error(msg)
        raise Error("expected True")


def assert_raises(name: String) raises:
    raise Error("expected Error to be raised in: " + name)


def assert_f32_near(a: Float32, b: Float32, eps: Float32) raises:
    var diff = a - b
    if diff < -eps or diff > eps:
        raise Error("f32 not near: " + String(a) + " vs " + String(b))


def assert_f64_near(a: Float64, b: Float64, eps: Float64) raises:
    var diff = a - b
    if diff < -eps or diff > eps:
        raise Error("f64 not near: " + String(a) + " vs " + String(b))


def _make_buf(size: Int) -> List[UInt8]:
    var b = List[UInt8](capacity=size)
    for _ in range(size):
        b.append(UInt8(0))
    return b^


# ============================================================================
# Phase 1 tests — LE read/write primitives
# ============================================================================


def test_write_read_u8_roundtrip() raises:
    var buf = _make_buf(4)
    write_u8(buf, 0, UInt8(0x42))
    assert_eq_u8(read_u8(buf, 0), UInt8(0x42))
    write_u8(buf, 3, UInt8(0xFF))
    assert_eq_u8(read_u8(buf, 3), UInt8(0xFF))


def test_write_read_u16_le_byte_order() raises:
    var buf = _make_buf(4)
    write_u16_le(buf, 0, UInt16(0xABCD))
    # little-endian: low byte first
    assert_eq_u8(buf[0], UInt8(0xCD), "low byte")
    assert_eq_u8(buf[1], UInt8(0xAB), "high byte")
    assert_eq_u16(read_u16_le(buf, 0), UInt16(0xABCD), "roundtrip")


def test_write_read_u32_le_roundtrip() raises:
    var buf = _make_buf(8)
    write_u32_le(buf, 0, UInt32(0xDEADBEEF))
    assert_eq_u8(buf[0], UInt8(0xEF), "byte0")
    assert_eq_u8(buf[1], UInt8(0xBE), "byte1")
    assert_eq_u8(buf[2], UInt8(0xAD), "byte2")
    assert_eq_u8(buf[3], UInt8(0xDE), "byte3")
    assert_eq_u32(read_u32_le(buf, 0), UInt32(0xDEADBEEF), "roundtrip")
    # also test at non-zero offset
    write_u32_le(buf, 4, UInt32(0x12345678))
    assert_eq_u32(read_u32_le(buf, 4), UInt32(0x12345678), "offset 4")


def test_write_read_i32_le_negative() raises:
    var buf = _make_buf(4)
    write_i32_le(buf, 0, Int32(-1))
    # -1 in two's complement = 0xFFFFFFFF
    assert_eq_u8(buf[0], UInt8(0xFF))
    assert_eq_u8(buf[1], UInt8(0xFF))
    assert_eq_u8(buf[2], UInt8(0xFF))
    assert_eq_u8(buf[3], UInt8(0xFF))
    assert_eq_i32(read_i32_le(buf, 0), Int32(-1), "roundtrip")
    write_i32_le(buf, 0, Int32(-2147483648))  # INT32_MIN
    assert_eq_i32(read_i32_le(buf, 0), Int32(-2147483648), "INT32_MIN")


def test_write_read_u64_le_roundtrip() raises:
    var buf = _make_buf(8)
    var val = UInt64(0xCAFEBABEDEADBEEF)
    write_u64_le(buf, 0, val)
    assert_eq_u64(read_u64_le(buf, 0), val, "roundtrip")
    # verify first byte is the least significant
    assert_eq_u8(buf[0], UInt8(0xEF), "lowest byte")
    assert_eq_u8(buf[7], UInt8(0xCA), "highest byte")


def test_write_read_f32_le_roundtrip() raises:
    var buf = _make_buf(4)
    var val = Float32(1.0)
    write_f32_le(buf, 0, val)
    var back = read_f32_le(buf, 0)
    # exact bit equality for 1.0 (IEEE 754 representable exactly)
    assert_true(back == val, "1.0 roundtrip")
    write_f32_le(buf, 0, Float32(-3.14))
    var back2 = read_f32_le(buf, 0)
    assert_true(back2 == Float32(-3.14), "-3.14 roundtrip")


def test_write_read_f64_le_roundtrip() raises:
    var buf = _make_buf(8)
    var val = Float64(3.141592653589793)
    write_f64_le(buf, 0, val)
    var back = read_f64_le(buf, 0)
    assert_true(back == val, "pi roundtrip")
    write_f64_le(buf, 0, Float64(0.0))
    assert_true(read_f64_le(buf, 0) == Float64(0.0), "zero roundtrip")


def test_padding_to_already_aligned() raises:
    assert_eq_int(padding_to(8, 4), 0, "8 mod 4")
    assert_eq_int(padding_to(0, 8), 0, "0 mod 8")
    assert_eq_int(padding_to(16, 8), 0, "16 mod 8")
    assert_eq_int(padding_to(4, 4), 0, "4 mod 4")


def test_padding_to_needs_padding() raises:
    assert_eq_int(padding_to(5, 4), 3, "5→4")
    assert_eq_int(padding_to(1, 8), 7, "1→8")
    assert_eq_int(padding_to(3, 4), 1, "3→4")
    assert_eq_int(padding_to(7, 8), 1, "7→8")
    assert_eq_int(padding_to(1, 2), 1, "1→2")


def test_read_out_of_bounds_raises() raises:
    var buf = _make_buf(3)
    # read_u32_le needs 4 bytes; pos=0 needs bytes 0..3 but buf only has 3
    var raised = False
    try:
        _ = read_u32_le(buf, 0)
    except:
        raised = True
    assert_true(raised, "read_u32_le on 3-byte buf should raise")

    var raised2 = False
    try:
        _ = read_u8(buf, 5)
    except:
        raised2 = True
    assert_true(raised2, "read_u8 past end should raise")

    var raised3 = False
    try:
        _ = read_u64_le(buf, 0)
    except:
        raised3 = True
    assert_true(raised3, "read_u64_le on 3-byte buf should raise")


# ============================================================================
# Phase 2 tests — FlatBufferBuilder scalars and strings
# ============================================================================


def test_builder_initial_state() raises:
    var b = FlatBufferBuilder(256)
    assert_eq_int(len(b._buf), 256, "buf size")
    assert_eq_int(b._head, 256, "head at end")
    assert_eq_u32(b.offset(), UInt32(0), "offset is 0")


def test_prepend_u8_single() raises:
    var b = FlatBufferBuilder(256)
    b.prepend_u8(UInt8(0x55))
    assert_eq_u32(b.offset(), UInt32(1), "offset after u8")
    assert_eq_u8(b._buf[b._head], UInt8(0x55), "value at head")


def test_prepend_u32_alignment() raises:
    var b = FlatBufferBuilder(256)
    # Prepend a u8 first to misalign, then prepend u32 — should insert 3 padding bytes
    b.prepend_u8(UInt8(0x01))
    _ = b._head
    b.prepend_u32(UInt32(0xDEADBEEF))
    # u32 needs 4-byte alignment: from tail side, (written+needed) % 4 == 0
    # The u32 itself is 4 bytes; head should be 4-byte aligned in the buffer
    assert_eq_int(b._head % 4, 0, "head aligned to 4")
    # Value at head must be correct LE encoding
    assert_eq_u8(b._buf[b._head],     UInt8(0xEF), "byte0")
    assert_eq_u8(b._buf[b._head + 1], UInt8(0xBE), "byte1")
    assert_eq_u8(b._buf[b._head + 2], UInt8(0xAD), "byte2")
    assert_eq_u8(b._buf[b._head + 3], UInt8(0xDE), "byte3")


def test_prepend_scalars_layout() raises:
    var b = FlatBufferBuilder(256)
    b.prepend_u8(UInt8(0xAA))
    b.prepend_u16(UInt16(0x1234))
    b.prepend_u32(UInt32(0x89ABCDEF))
    # Read back via read helpers using the finalized sub-buffer
    var head = b._head
    var buf = b._buf.copy()
    # u32 is lowest (prepended last so at head)
    assert_eq_u8(buf[head],     UInt8(0xEF), "u32 b0")
    assert_eq_u8(buf[head + 1], UInt8(0xCD), "u32 b1")
    assert_eq_u8(buf[head + 2], UInt8(0xAB), "u32 b2")
    assert_eq_u8(buf[head + 3], UInt8(0x89), "u32 b3")


def test_builder_grow_on_overflow() raises:
    var b = FlatBufferBuilder(64)
    # Prepend 300 u8 bytes to force multiple grows
    for i in range(300):
        b.prepend_u8(UInt8(i % 256))
    assert_eq_u32(b.offset(), UInt32(300), "offset after 300 bytes")
    # Verify a few values: the last prepended (i=299) is at head
    assert_eq_u8(b._buf[b._head], UInt8(299 % 256), "last prepended at head")
    # First prepended (i=0) is at tail-1
    assert_eq_u8(b._buf[len(b._buf) - 1], UInt8(0), "first prepended at tail")


def _buf_at_offset(b: FlatBufferBuilder, off: UInt32) -> Int:
    # Convert a UOffset (distance from tail) to absolute buf index
    return len(b._buf) - Int(off)


def test_create_string_hello() raises:
    var b = FlatBufferBuilder(256)
    var off = b.create_string("hello")
    # UOffset points to start of string object = length field
    var abs_pos = _buf_at_offset(b, off)
    # length field = 5
    assert_eq_u32(
        UInt32(b._buf[abs_pos])
        | (UInt32(b._buf[abs_pos + 1]) << 8)
        | (UInt32(b._buf[abs_pos + 2]) << 16)
        | (UInt32(b._buf[abs_pos + 3]) << 24),
        UInt32(5), "length")
    # bytes h,e,l,l,o
    assert_eq_u8(b._buf[abs_pos + 4], UInt8(ord("h")), "h")
    assert_eq_u8(b._buf[abs_pos + 5], UInt8(ord("e")), "e")
    assert_eq_u8(b._buf[abs_pos + 6], UInt8(ord("l")), "l1")
    assert_eq_u8(b._buf[abs_pos + 7], UInt8(ord("l")), "l2")
    assert_eq_u8(b._buf[abs_pos + 8], UInt8(ord("o")), "o")
    # null terminator
    assert_eq_u8(b._buf[abs_pos + 9], UInt8(0), "null")


def test_create_string_empty() raises:
    var b = FlatBufferBuilder(256)
    var off = b.create_string("")
    var abs_pos = _buf_at_offset(b, off)
    # length = 0
    assert_eq_u32(
        UInt32(b._buf[abs_pos])
        | (UInt32(b._buf[abs_pos + 1]) << 8)
        | (UInt32(b._buf[abs_pos + 2]) << 16)
        | (UInt32(b._buf[abs_pos + 3]) << 24),
        UInt32(0), "empty length")
    # null terminator immediately after length
    assert_eq_u8(b._buf[abs_pos + 4], UInt8(0), "null after empty")


def test_create_string_unicode() raises:
    # "café" = 'c','a','f','é' where é = 0xC3 0xA9 (UTF-8, 2 bytes)
    var b = FlatBufferBuilder(256)
    var off = b.create_string("café")
    var abs_pos = _buf_at_offset(b, off)
    # UTF-8 byte count: c(1) + a(1) + f(1) + é(2) = 5
    var length = (UInt32(b._buf[abs_pos])
        | (UInt32(b._buf[abs_pos + 1]) << 8)
        | (UInt32(b._buf[abs_pos + 2]) << 16)
        | (UInt32(b._buf[abs_pos + 3]) << 24))
    assert_eq_u32(length, UInt32(5), "byte length of café")
    assert_eq_u8(b._buf[abs_pos + 4], UInt8(ord("c")), "c")
    assert_eq_u8(b._buf[abs_pos + 5], UInt8(ord("a")), "a")
    assert_eq_u8(b._buf[abs_pos + 6], UInt8(ord("f")), "f")
    assert_eq_u8(b._buf[abs_pos + 7], UInt8(0xC3), "é high byte")
    assert_eq_u8(b._buf[abs_pos + 8], UInt8(0xA9), "é low byte")
    assert_eq_u8(b._buf[abs_pos + 9], UInt8(0), "null")


# ============================================================================
# Phase 3 tests — vectors, tables, finish
# ============================================================================


def test_create_vector_u8_empty() raises:
    var b = FlatBufferBuilder()
    var off = b.create_vector_u8(List[UInt8]())
    var abs_pos = _buf_at_offset(b, off)
    # count = 0
    assert_eq_u32(
        UInt32(b._buf[abs_pos])
        | (UInt32(b._buf[abs_pos + 1]) << 8)
        | (UInt32(b._buf[abs_pos + 2]) << 16)
        | (UInt32(b._buf[abs_pos + 3]) << 24),
        UInt32(0), "empty vector count")


def test_create_vector_u8_values() raises:
    var b = FlatBufferBuilder()
    var data = List[UInt8]()
    data.append(UInt8(1))
    data.append(UInt8(2))
    data.append(UInt8(3))
    var off = b.create_vector_u8(data)
    var abs_pos = _buf_at_offset(b, off)
    # count = 3
    assert_eq_u32(
        UInt32(b._buf[abs_pos])
        | (UInt32(b._buf[abs_pos + 1]) << 8)
        | (UInt32(b._buf[abs_pos + 2]) << 16)
        | (UInt32(b._buf[abs_pos + 3]) << 24),
        UInt32(3), "count")
    assert_eq_u8(b._buf[abs_pos + 4], UInt8(1), "elem0")
    assert_eq_u8(b._buf[abs_pos + 5], UInt8(2), "elem1")
    assert_eq_u8(b._buf[abs_pos + 6], UInt8(3), "elem2")


def test_create_vector_u32_alignment() raises:
    var b = FlatBufferBuilder()
    var data = List[UInt32]()
    data.append(UInt32(0xDEAD))
    data.append(UInt32(0xBEEF))
    var off = b.create_vector_u32(data)
    var abs_pos = _buf_at_offset(b, off)
    # count = 2
    assert_eq_u32(
        UInt32(b._buf[abs_pos])
        | (UInt32(b._buf[abs_pos + 1]) << 8)
        | (UInt32(b._buf[abs_pos + 2]) << 16)
        | (UInt32(b._buf[abs_pos + 3]) << 24),
        UInt32(2), "count")
    # elem0 at abs_pos+4
    assert_eq_u32(
        UInt32(b._buf[abs_pos + 4])
        | (UInt32(b._buf[abs_pos + 5]) << 8)
        | (UInt32(b._buf[abs_pos + 6]) << 16)
        | (UInt32(b._buf[abs_pos + 7]) << 24),
        UInt32(0xDEAD), "elem0")
    assert_eq_u32(
        UInt32(b._buf[abs_pos + 8])
        | (UInt32(b._buf[abs_pos + 9]) << 8)
        | (UInt32(b._buf[abs_pos + 10]) << 16)
        | (UInt32(b._buf[abs_pos + 11]) << 24),
        UInt32(0xBEEF), "elem1")


def test_start_end_table_empty() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    var toff = b.end_table()
    # Table was created — toff should be nonzero
    assert_true(Int(toff) > 0, "table offset > 0")
    # vtable should have been recorded
    assert_eq_int(len(b._vtables), 1, "one vtable recorded")


def test_table_one_i32_field() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(42))
    var toff = b.end_table()
    # Follow soffset from table to vtable
    var table_abs = len(b._buf) - Int(toff)
    var soffset = (Int32(b._buf[table_abs])
        | (Int32(b._buf[table_abs + 1]) << 8)
        | (Int32(b._buf[table_abs + 2]) << 16)
        | (Int32(b._buf[table_abs + 3]) << 24))
    var vtable_abs = table_abs - Int(soffset)
    assert_true(vtable_abs >= 0, "vtable at valid position")
    # vtable slot 0 should be nonzero (field is present)
    var slot0 = UInt16(b._buf[vtable_abs + 4]) | (UInt16(b._buf[vtable_abs + 5]) << 8)
    assert_true(Int(slot0) > 0, "slot 0 nonzero")


def test_soffset_matches_external_wire_format() raises:
    """Regression test for a real bug: this package's writer/reader used to
    agree with EACH OTHER on an inverted soffset sign convention
    (vtable_pos = table_pos + soffset, with soffset stored negative), which
    made every self-roundtrip test pass while producing files real Arrow/
    pyarrow rejected outright ("Verification of flatbuffer-encoded Footer
    failed"). The actual FlatBuffers wire format requires soffset to be
    POSITIVE, with vtable_pos = table_pos - soffset (verified directly
    against a real pyarrow-written .feather file's footer bytes). This test
    pins that external invariant directly, not just internal self-
    consistency, so a regression back to the inverted convention fails here
    even if every other (self-referential) test in this file still passes.
    """
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(42))
    var toff = b.end_table()
    var buf = b.finish(toff)

    var root = Int(read_u32_le(buf, 0))
    var soffset = read_i32_le(buf, root)
    # The actual bug: this used to be negative. A vtable is always written
    # before (at a lower absolute address than) the table that references
    # it, so a spec-correct soffset for a real table is always positive.
    assert_true(Int(soffset) > 0, "soffset must be positive per the external FlatBuffers wire format")

    var vt_abs = root - Int(soffset)
    assert_true(vt_abs >= 0 and vt_abs < root, "vtable_pos = table_pos - soffset must land before the table")
    var vt_size = Int(read_u16_le(buf, vt_abs))
    assert_true(vt_size >= 6, "vtable has header + one slot")

    # Cross-check this matches FlatBuffersReader's own resolution.
    var r = FlatBuffersReader(buf)
    var r_root = r.root()
    assert_eq_int(Int(r_root), root, "reader root matches manual root")


def test_table_field_absent() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(99))
    # slot 1 intentionally skipped
    var toff = b.end_table()
    var table_abs = len(b._buf) - Int(toff)
    var soffset = (Int32(b._buf[table_abs])
        | (Int32(b._buf[table_abs + 1]) << 8)
        | (Int32(b._buf[table_abs + 2]) << 16)
        | (Int32(b._buf[table_abs + 3]) << 24))
    var vtable_abs = table_abs - Int(soffset)
    var vtable_size = UInt16(b._buf[vtable_abs]) | (UInt16(b._buf[vtable_abs + 1]) << 8)
    # vtable has 1 slot (only slot 0 was added): 4 + 2*1 = 6 bytes
    assert_eq_u16(vtable_size, UInt16(6), "vtable size")
    var slot0 = UInt16(b._buf[vtable_abs + 4]) | (UInt16(b._buf[vtable_abs + 5]) << 8)
    assert_true(Int(slot0) > 0, "slot 0 present")
    # slot 1 is absent: slot_byte=6 >= vtable_size=6, reader returns 0 (default)
    # vtable correctly has no entry for slot 1 — this is standard FlatBuffers behavior


def test_vtable_deduplication() raises:
    var b = FlatBufferBuilder()
    # Build first table
    b.start_table()
    b.add_field_i32(0, Int32(1))
    var t1 = b.end_table()
    var vtables_after_first = len(b._vtables)
    # Build second identical-schema table
    b.start_table()
    b.add_field_i32(0, Int32(2))
    var t2 = b.end_table()
    # vtable count must NOT have increased (dedup)
    assert_eq_int(len(b._vtables), vtables_after_first, "vtable dedup")
    # Both table offsets must be different
    assert_true(t1 != t2, "different table offsets")


def test_finish_root_offset() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    var toff = b.end_table()
    var buf = b.finish(toff)
    # bytes 0..3 = root UOffset (position of root table in result buffer)
    var root = Int(UInt32(buf[0])
        | (UInt32(buf[1]) << 8)
        | (UInt32(buf[2]) << 16)
        | (UInt32(buf[3]) << 24))
    # root must be a valid index into buf, past the 4-byte header
    assert_true(root > 0 and root < len(buf), "root within buffer")
    # soffset at root must point to a valid vtable position
    var soff = Int32(buf[root]) | (Int32(buf[root+1]) << 8) | (Int32(buf[root+2]) << 16) | (Int32(buf[root+3]) << 24)
    var vt_abs = root - Int(soff)
    assert_true(vt_abs >= 0 and vt_abs < len(buf), "vtable within buffer")
    # vtable_size at vtable must be >= 4 (minimum: just the 4-byte header)
    var vt_size = Int(UInt16(buf[vt_abs]) | (UInt16(buf[vt_abs + 1]) << 8))
    assert_true(vt_size >= 4, "vtable header present")


def test_table_with_string_field() raises:
    var b = FlatBufferBuilder()
    var soff = b.create_string("mojo")
    b.start_table()
    b.add_field_offset(0, soff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    # Verify: root → table → follow offset field → string length = 4
    var root = Int(UInt32(buf[0]) | (UInt32(buf[1]) << 8) | (UInt32(buf[2]) << 16) | (UInt32(buf[3]) << 24))
    # soffset at root
    var so = Int32(buf[root]) | (Int32(buf[root + 1]) << 8) | (Int32(buf[root + 2]) << 16) | (Int32(buf[root + 3]) << 24)
    var vt_abs = root - Int(so)
    # slot 0 voffset
    var slot0 = Int(UInt16(buf[vt_abs + 4]) | (UInt16(buf[vt_abs + 5]) << 8))
    assert_true(slot0 > 0, "slot0 present")
    # field ref position
    var ref_pos = root + slot0
    var str_rel = Int(UInt32(buf[ref_pos]) | (UInt32(buf[ref_pos + 1]) << 8) | (UInt32(buf[ref_pos + 2]) << 16) | (UInt32(buf[ref_pos + 3]) << 24))
    var str_pos = ref_pos + str_rel
    var str_len = Int(UInt32(buf[str_pos]) | (UInt32(buf[str_pos + 1]) << 8) | (UInt32(buf[str_pos + 2]) << 16) | (UInt32(buf[str_pos + 3]) << 24))
    assert_eq_int(str_len, 4, "string length")
    assert_eq_u8(buf[str_pos + 4], UInt8(ord("m")), "m")
    assert_eq_u8(buf[str_pos + 5], UInt8(ord("o")), "o")
    assert_eq_u8(buf[str_pos + 6], UInt8(ord("j")), "j")
    assert_eq_u8(buf[str_pos + 7], UInt8(ord("o")), "o2")


def test_nested_table() raises:
    # Inner table: one i32 field (value=99)
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(99))
    var inner = b.end_table()
    # Outer table: one offset field pointing to inner
    b.start_table()
    b.add_field_offset(0, inner)
    var outer = b.end_table()
    var buf = b.finish(outer)
    # Navigate: root → outer table → inner table → field = 99
    var root = Int(UInt32(buf[0]) | (UInt32(buf[1]) << 8) | (UInt32(buf[2]) << 16) | (UInt32(buf[3]) << 24))
    var so = Int32(buf[root]) | (Int32(buf[root+1]) << 8) | (Int32(buf[root+2]) << 16) | (Int32(buf[root+3]) << 24)
    var vt = root - Int(so)
    var slot0 = Int(UInt16(buf[vt + 4]) | (UInt16(buf[vt + 5]) << 8))
    var ref_pos = root + slot0
    var inner_rel = Int(UInt32(buf[ref_pos]) | (UInt32(buf[ref_pos+1]) << 8) | (UInt32(buf[ref_pos+2]) << 16) | (UInt32(buf[ref_pos+3]) << 24))
    var inner_abs = ref_pos + inner_rel
    # Now read inner table field 0
    var iso = Int32(buf[inner_abs]) | (Int32(buf[inner_abs+1]) << 8) | (Int32(buf[inner_abs+2]) << 16) | (Int32(buf[inner_abs+3]) << 24)
    var ivt = inner_abs - Int(iso)
    var islot0 = Int(UInt16(buf[ivt + 4]) | (UInt16(buf[ivt + 5]) << 8))
    var ival_pos = inner_abs + islot0
    var ival = Int32(buf[ival_pos]) | (Int32(buf[ival_pos+1]) << 8) | (Int32(buf[ival_pos+2]) << 16) | (Int32(buf[ival_pos+3]) << 24)
    assert_eq_i32(ival, Int32(99), "inner field value")


# ============================================================================
# Phase 4 tests — FlatBuffersReader scalars and strings
# ============================================================================


def test_reader_root_offset() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(7))
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var root = r.root()
    # root must be a valid position past the 4-byte header and within the buffer
    assert_true(Int(root) >= 4, "root >= 4")
    assert_true(Int(root) < len(r._buf), "root < len(buf)")


def test_reader_vtable_resolution() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(5))
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var vt_pos = r._vtable_pos(tp)
    # vtable must be before the table in the buffer (lower index)
    assert_true(vt_pos >= 0, "vtable >= 0")
    assert_true(vt_pos < Int(tp), "vtable before table")
    # vtable_size at vt_pos must be at least 6 (header + 1 slot)
    var vt_size = Int(UInt16(r._buf[vt_pos]) | (UInt16(r._buf[vt_pos + 1]) << 8))
    assert_true(vt_size >= 6, "vtable_size >= 6")


def test_reader_scalar_i32() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(1234))
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    assert_eq_i32(r.read_i32(tp, 0), Int32(1234), "i32 roundtrip")


def test_reader_scalar_f64() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_f64(0, Float64(3.141592653589793))
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var val = r.read_f64(tp, 0)
    # exact IEEE 754 roundtrip for a stored-then-read value
    assert_true(val == Float64(3.141592653589793), "f64 roundtrip")


def test_reader_scalar_bool_true() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_bool(0, True)
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    assert_true(r.read_bool(tp, 0), "bool True roundtrip")


def test_reader_scalar_bool_false() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_bool(0, False)
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    assert_true(not r.read_bool(tp, 0), "bool False roundtrip")


def test_reader_absent_field_returns_default() raises:
    # Build a table with only slot 0; slot 1 and 2 are absent
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(42))
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    # slot 0 present
    assert_eq_i32(r.read_i32(tp, 0), Int32(42), "slot 0 present")
    # slot 1 absent — should return default
    assert_eq_i32(r.read_i32(tp, 1, Int32(-99)), Int32(-99), "slot 1 default")
    # slot 2 absent — default 0
    assert_eq_i32(r.read_i32(tp, 2), Int32(0), "slot 2 zero default")


def test_reader_string_field() raises:
    var b = FlatBufferBuilder()
    var soff = b.create_string("flatbuffers")
    b.start_table()
    b.add_field_offset(0, soff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var s = r.read_string(tp, 0)
    assert_true(s == "flatbuffers", "string roundtrip: " + s)


def test_reader_string_unicode() raises:
    # "日本語" = 3 CJK characters, 9 bytes in UTF-8
    var b = FlatBufferBuilder()
    var soff = b.create_string("日本語")
    b.start_table()
    b.add_field_offset(0, soff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var s = r.read_string(tp, 0)
    assert_true(s == "日本語", "unicode string roundtrip: " + s)


def test_reader_multi_field_table() raises:
    # Table with slot 0=i32(42), slot 1=f32(1.5), slot 2=string("hello")
    var b = FlatBufferBuilder()
    var soff = b.create_string("hello")
    b.start_table()
    b.add_field_i32(0, Int32(42))
    b.add_field_f32(1, Float32(1.5))
    b.add_field_offset(2, soff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    assert_eq_i32(r.read_i32(tp, 0), Int32(42), "i32 field")
    assert_true(r.read_f32(tp, 1) == Float32(1.5), "f32 field")
    var s = r.read_string(tp, 2)
    assert_true(s == "hello", "string field: " + s)


# ============================================================================
# Phase 5 tests — FlatBuffersReader vectors, nested tables, unions
# ============================================================================


def test_reader_vector_u8() raises:
    var b = FlatBufferBuilder()
    var data = List[UInt8]()
    data.append(UInt8(10))
    data.append(UInt8(20))
    data.append(UInt8(30))
    var voff = b.create_vector_u8(data)
    b.start_table()
    b.add_field_offset(0, voff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var vec_pos = r.read_vector(tp, 0)
    assert_eq_u32(r.vector_len(vec_pos), UInt32(3), "len")
    assert_eq_u8(r.vec_u8(vec_pos, UInt32(0)), UInt8(10), "elem0")
    assert_eq_u8(r.vec_u8(vec_pos, UInt32(1)), UInt8(20), "elem1")
    assert_eq_u8(r.vec_u8(vec_pos, UInt32(2)), UInt8(30), "elem2")


def test_reader_vector_u32() raises:
    var b = FlatBufferBuilder()
    var data = List[UInt32]()
    data.append(UInt32(100))
    data.append(UInt32(200))
    data.append(UInt32(300))
    var voff = b.create_vector_u32(data)
    b.start_table()
    b.add_field_offset(0, voff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var vec_pos = r.read_vector(tp, 0)
    assert_eq_u32(r.vector_len(vec_pos), UInt32(3), "len")
    assert_eq_u32(r.vec_u32(vec_pos, UInt32(0)), UInt32(100), "elem0")
    assert_eq_u32(r.vec_u32(vec_pos, UInt32(1)), UInt32(200), "elem1")
    assert_eq_u32(r.vec_u32(vec_pos, UInt32(2)), UInt32(300), "elem2")


def test_reader_vector_length_zero() raises:
    var b = FlatBufferBuilder()
    var voff = b.create_vector_u8(List[UInt8]())
    b.start_table()
    b.add_field_offset(0, voff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var vec_pos = r.read_vector(tp, 0)
    assert_eq_u32(r.vector_len(vec_pos), UInt32(0), "empty len")


def test_reader_vector_of_strings() raises:
    var b = FlatBufferBuilder()
    var s1 = b.create_string("foo")
    var s2 = b.create_string("bar")
    var offsets = List[UInt32]()
    offsets.append(s1)
    offsets.append(s2)
    var voff = b.create_vector_offsets(offsets)
    b.start_table()
    b.add_field_offset(0, voff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var vec_pos = r.read_vector(tp, 0)
    assert_eq_u32(r.vector_len(vec_pos), UInt32(2), "len")
    var str0 = r.vec_string(vec_pos, UInt32(0))
    assert_true(str0 == "foo", "str0: " + str0)
    var str1 = r.vec_string(vec_pos, UInt32(1))
    assert_true(str1 == "bar", "str1: " + str1)


def test_reader_nested_table() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(99))
    var inner = b.end_table()
    b.start_table()
    b.add_field_offset(0, inner)
    var outer = b.end_table()
    var buf = b.finish(outer)
    var r = FlatBuffersReader(buf)
    var outer_tp = r.root()
    var inner_tp = r.read_table(outer_tp, 0)
    assert_eq_i32(r.read_i32(inner_tp, 0), Int32(99), "nested i32")


def test_reader_deeply_nested() raises:
    # A → B → C → i32=77
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(77))
    var c = b.end_table()
    b.start_table()
    b.add_field_offset(0, c)
    var bv = b.end_table()
    b.start_table()
    b.add_field_offset(0, bv)
    var a = b.end_table()
    var buf = b.finish(a)
    var r = FlatBuffersReader(buf)
    var a_tp = r.root()
    var b_tp = r.read_table(a_tp, 0)
    var c_tp = r.read_table(b_tp, 0)
    assert_eq_i32(r.read_i32(c_tp, 0), Int32(77), "deep nested i32")


def test_reader_vector_of_tables() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(10))
    var t1 = b.end_table()
    b.start_table()
    b.add_field_i32(0, Int32(20))
    var t2 = b.end_table()
    var offsets = List[UInt32]()
    offsets.append(t1)
    offsets.append(t2)
    var voff = b.create_vector_offsets(offsets)
    b.start_table()
    b.add_field_offset(0, voff)
    var root_toff = b.end_table()
    var buf = b.finish(root_toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var vec_pos = r.read_vector(tp, 0)
    assert_eq_u32(r.vector_len(vec_pos), UInt32(2), "len")
    var inner1 = r.vec_offset(vec_pos, UInt32(0))
    assert_eq_i32(r.read_i32(inner1, 0), Int32(10), "table0 i32")
    var inner2 = r.vec_offset(vec_pos, UInt32(1))
    assert_eq_i32(r.read_i32(inner2, 0), Int32(20), "table1 i32")


def test_reader_union_present() raises:
    # Union: type slot=2 (u8), value slot=3 (UOffset to inner table)
    # Inner table has i32=55 at slot 0
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(55))
    var inner = b.end_table()
    b.start_table()
    b.add_field_u8(2, UInt8(2))
    b.add_field_offset(3, inner)
    var outer = b.end_table()
    var buf = b.finish(outer)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    assert_eq_u8(r.union_type(tp, 2), UInt8(2), "union type=2")
    var union_tp = r.union_table(tp, 3)
    assert_eq_i32(r.read_i32(union_tp, 0), Int32(55), "union table value")


def test_reader_union_type_zero() raises:
    # No union set: type slot absent → type=0, value slot absent → union_table raises
    var b = FlatBufferBuilder()
    b.start_table()
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    # absent u8 field returns default 0
    assert_eq_u8(r.union_type(tp, 2), UInt8(0), "absent type = 0")
    var raised = False
    try:
        _ = r.union_table(tp, 3)
    except:
        raised = True
    assert_true(raised, "union_table raises when absent")


def test_reader_vector_bounds_check() raises:
    var b = FlatBufferBuilder()
    var data = List[UInt8]()
    data.append(UInt8(1))
    data.append(UInt8(2))
    data.append(UInt8(3))
    var voff = b.create_vector_u8(data)
    b.start_table()
    b.add_field_offset(0, voff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var vec_pos = r.read_vector(tp, 0)
    # Index 5 in a len-3 vector must raise
    var raised = False
    try:
        _ = r.vec_u8(vec_pos, UInt32(5))
    except:
        raised = True
    assert_true(raised, "index 5 in len-3 vector should raise")


# ============================================================================
# Phase 6 tests — edge cases, growth stress, v1.0.0
# ============================================================================


def test_missing_field_default_i32() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(1))
    # slot 1 absent
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    assert_eq_i32(r.read_i32(tp, 1, Int32(-42)), Int32(-42), "default -42")
    assert_eq_i32(r.read_i32(tp, 1), Int32(0), "default 0")


def test_missing_field_default_f64() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(1))
    # slot 1 absent
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    assert_f64_near(r.read_f64(tp, 1, Float64(3.14)), Float64(3.14), Float64(1e-15))
    assert_f64_near(r.read_f64(tp, 1), Float64(0.0), Float64(1e-15))


def test_missing_string_raises() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var raised = False
    try:
        _ = r.read_string(tp, 0)
    except:
        raised = True
    assert_true(raised, "absent string slot must raise")


def test_missing_offset_raises() raises:
    var b = FlatBufferBuilder()
    b.start_table()
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var raised = False
    try:
        _ = r.read_offset(tp, 0)
    except:
        raised = True
    assert_true(raised, "absent offset slot must raise")


def test_buffer_growth_boundary() raises:
    # Builder with capacity 16; write exactly 16 bytes, then 1 more → growth
    var b = FlatBufferBuilder(16)
    for i in range(16):
        b.prepend_u8(UInt8(i + 1))
    # At this point _head == 0; one more byte forces growth
    b.prepend_u8(UInt8(0xFF))
    # Verify all 17 bytes are intact
    assert_eq_u32(b.offset(), UInt32(17), "offset after 17 bytes")
    assert_eq_u8(b._buf[b._head], UInt8(0xFF), "last byte correct")
    assert_eq_u8(b._buf[len(b._buf) - 1], UInt8(1), "first byte correct")


def test_buffer_growth_50_strings() raises:
    var b = FlatBufferBuilder()
    var str_offs = List[UInt32]()
    for i in range(50):
        var off = b.create_string("s" + String(i))
        str_offs.append(off)
    var voff = b.create_vector_offsets(str_offs)
    b.start_table()
    b.add_field_offset(0, voff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var vec_pos = r.read_vector(tp, 0)
    assert_eq_u32(r.vector_len(vec_pos), UInt32(50), "50 strings")
    for i in range(50):
        var s = r.vec_string(vec_pos, UInt32(i))
        var expected = "s" + String(i)
        assert_true(s == expected, "str" + String(i) + ": " + s)


def test_empty_string_roundtrip() raises:
    var b = FlatBufferBuilder()
    var soff = b.create_string("")
    b.start_table()
    b.add_field_offset(0, soff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var s = r.read_string(tp, 0)
    assert_true(s == "", "empty string: '" + s + "'")


def test_empty_vector_u32() raises:
    var b = FlatBufferBuilder()
    var voff = b.create_vector_u32(List[UInt32]())
    b.start_table()
    b.add_field_offset(0, voff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var vec_pos = r.read_vector(tp, 0)
    assert_eq_u32(r.vector_len(vec_pos), UInt32(0), "empty vec len=0")


def test_vtable_dedup_10_identical() raises:
    var b = FlatBufferBuilder()
    for i in range(10):
        b.start_table()
        b.add_field_i32(0, Int32(i))
        _ = b.end_table()
    # All 10 tables share one vtable schema → _vtables.size == 1
    assert_eq_int(len(b._vtables), 1, "10 identical tables → 1 vtable")


def test_full_composite_roundtrip() raises:
    var b = FlatBufferBuilder()
    # Inner nested table
    b.start_table()
    b.add_field_i32(0, Int32(42))
    var inner = b.end_table()
    # String
    var soff = b.create_string("composite")
    # u32 vector [1, 2, 3]
    var data = List[UInt32]()
    data.append(UInt32(1))
    data.append(UInt32(2))
    data.append(UInt32(3))
    var voff = b.create_vector_u32(data)
    # Outer table: slot 0=i32, slot 1=string, slot 2=vec, slot 3=nested
    b.start_table()
    b.add_field_i32(0, Int32(99))
    b.add_field_offset(1, soff)
    b.add_field_offset(2, voff)
    b.add_field_offset(3, inner)
    var outer = b.end_table()
    var buf = b.finish(outer)
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    assert_eq_i32(r.read_i32(tp, 0), Int32(99), "i32")
    var s = r.read_string(tp, 1)
    assert_true(s == "composite", "string: " + s)
    var vec_pos = r.read_vector(tp, 2)
    assert_eq_u32(r.vector_len(vec_pos), UInt32(3), "vec len")
    assert_eq_u32(r.vec_u32(vec_pos, UInt32(0)), UInt32(1), "vec[0]")
    assert_eq_u32(r.vec_u32(vec_pos, UInt32(1)), UInt32(2), "vec[1]")
    assert_eq_u32(r.vec_u32(vec_pos, UInt32(2)), UInt32(3), "vec[2]")
    var inner_tp = r.read_table(tp, 3)
    assert_eq_i32(r.read_i32(inner_tp, 0), Int32(42), "nested i32")


# ============================================================================
# Security: adversarial / malicious buffer tests
# ============================================================================


def test_adversarial_all_zeros() raises:
    # 64-byte all-zero buffer: root=0, vtable_size=0 → all fields absent.
    # Scalar reads must return defaults; string/offset reads must raise.
    var buf = List[UInt8]()
    for _ in range(64):
        buf.append(UInt8(0))
    var r = FlatBuffersReader(buf)
    var tp = r.root()  # root=0 (valid pos in 64-byte buf)
    assert_eq_i32(r.read_i32(tp, 0, Int32(-1)), Int32(-1), "default from zeros buf")
    var raised = False
    try:
        _ = r.read_string(tp, 0)
    except:
        raised = True
    assert_true(raised, "absent string raises on zeros buf")


def test_adversarial_all_0xff() raises:
    # 64-byte 0xFF buffer: root = 0xFFFFFFFF which is far past the buffer end.
    # _vtable_pos must raise when trying to read soffset at that position.
    var buf = List[UInt8]()
    for _ in range(64):
        buf.append(UInt8(0xFF))
    var r = FlatBuffersReader(buf)
    var raised = False
    try:
        _ = r.root()  # returns 0xFFFFFFFF
        var tp = UInt32(0xFFFFFFFF)
        _ = r._vtable_pos(tp)  # tries read_i32_le at pos 0xFFFFFFFF → raises
    except:
        raised = True
    assert_true(raised, "0xFF buf: vtable read past end must raise")


def test_adversarial_truncated_buffer() raises:
    # 3-byte buffer: not even enough for the root UOffset (needs 4 bytes).
    var buf = List[UInt8]()
    buf.append(UInt8(0x00))
    buf.append(UInt8(0x00))
    buf.append(UInt8(0x00))
    var r = FlatBuffersReader(buf)
    var raised = False
    try:
        _ = r.root()
    except:
        raised = True
    assert_true(raised, "3-byte buf: root() must raise")


def test_adversarial_root_past_end() raises:
    # 8-byte buffer where root UOffset = 100 (past the 8-byte buffer end).
    # Reading the soffset for that table position must raise.
    var buf = List[UInt8]()
    buf.append(UInt8(100))  # root = 100 LE
    buf.append(UInt8(0))
    buf.append(UInt8(0))
    buf.append(UInt8(0))
    for _ in range(4):
        buf.append(UInt8(0))
    var r = FlatBuffersReader(buf)
    var raised = False
    try:
        var tp = r.root()           # = 100
        _ = r._vtable_pos(tp)       # read_i32_le at pos 100, len=8 → raises
    except:
        raised = True
    assert_true(raised, "root past end: vtable read must raise")


def test_adversarial_negative_vtable_pos() raises:
    # Craft soffset = -100 so vtable_pos = table_pos + soffset < 0 → raises.
    # Buffer: [root_lo,0,0,0, soff_lo,soff_hi,soff_hi,soff_hi, ...]
    # root = 4 (table at byte 4), soffset = -100 → vtable at 4-100 = -96.
    var buf = List[UInt8]()
    # bytes 0-3: root = 4
    buf.append(UInt8(4))
    buf.append(UInt8(0))
    buf.append(UInt8(0))
    buf.append(UInt8(0))
    # bytes 4-7: soffset = -100 in LE two's-complement (0xFFFFFF9C)
    buf.append(UInt8(0x9C))
    buf.append(UInt8(0xFF))
    buf.append(UInt8(0xFF))
    buf.append(UInt8(0xFF))
    for _ in range(8):
        buf.append(UInt8(0))
    var r = FlatBuffersReader(buf)
    var raised = False
    try:
        var tp = r.root()          # = 4
        _ = r._vtable_pos(tp)      # vt_pos = 4 + (-100) = -96 < 0 → raises
    except:
        raised = True
    assert_true(raised, "negative vtable_pos must raise")


def test_adversarial_string_length_oob() raises:
    # Build a real buffer with a short string, then corrupt the string length
    # field to 0xFFFFFFFF so it claims far more bytes than the buffer holds.
    var b = FlatBufferBuilder()
    var soff = b.create_string("hi")
    b.start_table()
    b.add_field_offset(0, soff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    # Navigate to the string length field and corrupt it
    var r0 = FlatBuffersReader(buf)
    var tp0 = r0.root()
    var voff = r0._field_voffset(tp0, 0)
    var ref_pos = Int(tp0) + Int(voff)
    var rel = Int(read_u32_le(buf, ref_pos))
    var str_pos = ref_pos + rel
    # Overwrite length with 0xFFFFFFFF
    write_u32_le(buf, str_pos, UInt32(0xFFFFFFFF))
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var raised = False
    try:
        _ = r.read_string(tp, 0)
    except:
        raised = True
    assert_true(raised, "string length oob must raise")


def test_adversarial_vector_count_huge() raises:
    # Build a real vector, corrupt the count field to 0xFFFFFFFF, then try
    # to access element 0. read_u8 bounds check must catch the OOB access.
    var b = FlatBufferBuilder()
    var data = List[UInt8]()
    data.append(UInt8(1))
    data.append(UInt8(2))
    var voff = b.create_vector_u8(data)
    b.start_table()
    b.add_field_offset(0, voff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    # Find vector position and corrupt count
    var r0 = FlatBuffersReader(buf)
    var tp0 = r0.root()
    var vec_pos = r0.read_vector(tp0, 0)
    write_u32_le(buf, Int(vec_pos), UInt32(0xFFFFFFFF))
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var vp = r.read_vector(tp, 0)
    # Element 2 (past the real 2 elements) is within the buffer bytes,
    # but element at a large index must fail bounds check.
    var raised = False
    try:
        _ = r.vec_u8(vp, UInt32(100))  # 100 < 0xFFFFFFFF (passes vlen check)
                                        # but pos may be past buf end → raises
    except:
        raised = True
    assert_true(raised, "huge vector count: oob element access must raise")


def test_adversarial_vtable_size_huge() raises:
    # Build a valid table, then corrupt vtable_size to 0xFFFF.
    # _field_voffset should still not read past the buffer (defense-in-depth check).
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(42))
    var toff = b.end_table()
    var buf = b.finish(toff)
    # Find vtable position and corrupt its size field
    var r0 = FlatBuffersReader(buf)
    var tp0 = r0.root()
    var vt = r0._vtable_pos(tp0)
    write_u16_le(buf, vt, UInt16(0xFFFF))
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    # Requesting a far slot (slot 1000) with huge vt_size:
    # slot_byte = 4 + 1000*2 = 2004. Check: 2004+1 >= 0xFFFF → False (passes vt_size check).
    # Defense-in-depth: vt + 2004 >= len(buf) → returns 0 (not crash).
    var voff = r._field_voffset(tp, 1000)
    assert_eq_u16(voff, UInt16(0), "huge vtable_size: far slot must return 0")


def test_adversarial_corrupt_vtable_slot() raises:
    # Build a valid table, corrupt a vtable slot VOffset to point past the
    # object end so read_i32_le has to bounds-check it.
    var b = FlatBufferBuilder()
    b.start_table()
    b.add_field_i32(0, Int32(7))
    var toff = b.end_table()
    var buf = b.finish(toff)
    # Corrupt slot 0 VOffset to 0xFFFF (far past object)
    var r0 = FlatBuffersReader(buf)
    var tp0 = r0.root()
    var vt = r0._vtable_pos(tp0)
    write_u16_le(buf, vt + 4, UInt16(0xFFFF))
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var raised = False
    try:
        _ = r.read_i32(tp, 0)  # voff=0xFFFF → field_pos = tp+0xFFFF (past buf) → raises
    except:
        raised = True
    assert_true(raised, "corrupt vtable slot pointing oob must raise")


def test_adversarial_self_referential_offset() raises:
    # A UOffset that points exactly back to itself forms a logical cycle.
    # The reader must not hang — it just returns a new (possibly invalid) position.
    var b = FlatBufferBuilder()
    var soff = b.create_string("x")
    b.start_table()
    b.add_field_offset(0, soff)
    var toff = b.end_table()
    var buf = b.finish(toff)
    # Corrupt the string UOffset field to 0 (relative offset = 0 means
    # the "string" starts at the field's own position — a degenerate cycle).
    var r0 = FlatBuffersReader(buf)
    var tp0 = r0.root()
    var voff0 = r0._field_voffset(tp0, 0)
    var ref_pos = Int(tp0) + Int(voff0)
    write_u32_le(buf, ref_pos, UInt32(0))  # offset = 0 → str_pos = ref_pos + 0 = ref_pos
    # read_string follows the (now zero) offset: str_pos = ref_pos.
    # The "length" field read at ref_pos will be whatever bytes are there.
    # Either it finds a huge length and raises, or finds a valid length.
    # Important: it must NOT loop infinitely.
    var r = FlatBuffersReader(buf)
    var tp = r.root()
    try:
        _ = r.read_string(tp, 0)  # may raise or succeed — must not hang
    except:
        pass
    # Pass regardless of raise/no-raise: the key is it terminates.
    assert_true(True, "self-referential offset must terminate")


# ============================================================================
# Struct vector tests (create_vector_structs / vec_struct_bytes)
# ============================================================================


def test_create_vector_structs_16byte() raises:
    # Simulate two FieldNode-like structs: each 16 bytes = [i64 length][i64 null_count]
    # struct0: length=100, null_count=5
    # struct1: length=200, null_count=0
    var data = List[UInt8](capacity=32)
    for _ in range(32):
        data.append(UInt8(0))
    write_i64_le(data, 0, Int64(100))
    write_i64_le(data, 8, Int64(5))
    write_i64_le(data, 16, Int64(200))
    write_i64_le(data, 24, Int64(0))

    var b = FlatBufferBuilder(64)
    var vec_off = b.create_vector_structs(data, 2, 16, 8)
    b.start_table()
    b.add_field_offset(0, vec_off)
    var toff = b.end_table()
    var buf = b.finish(toff)
    _ = len(buf)

    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var vec_pos = r.read_vector(tp, 0)
    assert_eq_u32(r.vector_len(vec_pos), UInt32(2), "struct vec count")

    var s0 = r.vec_struct_bytes(vec_pos, UInt32(0), 16)
    var s1 = r.vec_struct_bytes(vec_pos, UInt32(1), 16)
    assert_eq_u32(UInt32(len(s0)), UInt32(16), "struct0 size")
    assert_eq_u32(UInt32(len(s1)), UInt32(16), "struct1 size")

    # Verify struct0 fields via LE reads
    var len0 = read_i64_le(s0, 0)
    var nc0  = read_i64_le(s0, 8)
    assert_true(len0 == Int64(100), "struct0 length: " + String(len0))
    assert_true(nc0  == Int64(5),   "struct0 null_count: " + String(nc0))

    var len1 = read_i64_le(s1, 0)
    var nc1  = read_i64_le(s1, 8)
    assert_true(len1 == Int64(200), "struct1 length: " + String(len1))
    assert_true(nc1  == Int64(0),   "struct1 null_count: " + String(nc1))


def test_create_vector_structs_empty() raises:
    # Zero-element struct vector — count must be 0, no bytes.
    var data = List[UInt8]()
    var b = FlatBufferBuilder(32)
    var vec_off = b.create_vector_structs(data, 0, 16, 8)
    b.start_table()
    b.add_field_offset(0, vec_off)
    var toff = b.end_table()
    var buf = b.finish(toff)
    _ = len(buf)

    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var vec_pos = r.read_vector(tp, 0)
    assert_eq_u32(r.vector_len(vec_pos), UInt32(0), "empty struct vec count")


def test_vec_struct_bytes_oob() raises:
    # Accessing index >= count must raise.
    var data = List[UInt8]()
    for _ in range(16):
        data.append(UInt8(0))
    var b = FlatBufferBuilder(64)
    var vec_off = b.create_vector_structs(data, 1, 16, 8)
    b.start_table()
    b.add_field_offset(0, vec_off)
    var toff = b.end_table()
    var buf = b.finish(toff)
    _ = len(buf)

    var r = FlatBuffersReader(buf)
    var tp = r.root()
    var vec_pos = r.read_vector(tp, 0)
    var raised = False
    try:
        _ = r.vec_struct_bytes(vec_pos, UInt32(1), 16)
    except:
        raised = True
    assert_true(raised, "expected oob raise for index 1 in 1-element struct vec")


# ============================================================================
# Test runner
# ============================================================================


def run_test[test_fn: def() thin raises -> None](
    name: String,
    mut passed: Int,
    mut failed: Int,
):
    try:
        test_fn()
        passed += 1
        print("  PASS:", name)
    except e:
        failed += 1
        print("  FAIL:", name, "--", String(e))


def main() raises:
    print("=== flatbuffers tests ===")
    var passed = 0
    var failed = 0

    run_test[test_write_read_u8_roundtrip]("test_write_read_u8_roundtrip", passed, failed)
    run_test[test_write_read_u16_le_byte_order]("test_write_read_u16_le_byte_order", passed, failed)
    run_test[test_write_read_u32_le_roundtrip]("test_write_read_u32_le_roundtrip", passed, failed)
    run_test[test_write_read_i32_le_negative]("test_write_read_i32_le_negative", passed, failed)
    run_test[test_write_read_u64_le_roundtrip]("test_write_read_u64_le_roundtrip", passed, failed)
    run_test[test_write_read_f32_le_roundtrip]("test_write_read_f32_le_roundtrip", passed, failed)
    run_test[test_write_read_f64_le_roundtrip]("test_write_read_f64_le_roundtrip", passed, failed)
    run_test[test_padding_to_already_aligned]("test_padding_to_already_aligned", passed, failed)
    run_test[test_padding_to_needs_padding]("test_padding_to_needs_padding", passed, failed)
    run_test[test_read_out_of_bounds_raises]("test_read_out_of_bounds_raises", passed, failed)

    # Phase 2
    run_test[test_builder_initial_state]("test_builder_initial_state", passed, failed)
    run_test[test_prepend_u8_single]("test_prepend_u8_single", passed, failed)
    run_test[test_prepend_u32_alignment]("test_prepend_u32_alignment", passed, failed)
    run_test[test_prepend_scalars_layout]("test_prepend_scalars_layout", passed, failed)
    run_test[test_builder_grow_on_overflow]("test_builder_grow_on_overflow", passed, failed)
    run_test[test_create_string_hello]("test_create_string_hello", passed, failed)
    run_test[test_create_string_empty]("test_create_string_empty", passed, failed)
    run_test[test_create_string_unicode]("test_create_string_unicode", passed, failed)

    # Phase 3
    run_test[test_create_vector_u8_empty]("test_create_vector_u8_empty", passed, failed)
    run_test[test_create_vector_u8_values]("test_create_vector_u8_values", passed, failed)
    run_test[test_create_vector_u32_alignment]("test_create_vector_u32_alignment", passed, failed)
    run_test[test_start_end_table_empty]("test_start_end_table_empty", passed, failed)
    run_test[test_table_one_i32_field]("test_table_one_i32_field", passed, failed)
    run_test[test_soffset_matches_external_wire_format]("test_soffset_matches_external_wire_format", passed, failed)
    run_test[test_table_field_absent]("test_table_field_absent", passed, failed)
    run_test[test_vtable_deduplication]("test_vtable_deduplication", passed, failed)
    run_test[test_finish_root_offset]("test_finish_root_offset", passed, failed)
    run_test[test_table_with_string_field]("test_table_with_string_field", passed, failed)
    run_test[test_nested_table]("test_nested_table", passed, failed)

    # Phase 4
    run_test[test_reader_root_offset]("test_reader_root_offset", passed, failed)
    run_test[test_reader_vtable_resolution]("test_reader_vtable_resolution", passed, failed)
    run_test[test_reader_scalar_i32]("test_reader_scalar_i32", passed, failed)
    run_test[test_reader_scalar_f64]("test_reader_scalar_f64", passed, failed)
    run_test[test_reader_scalar_bool_true]("test_reader_scalar_bool_true", passed, failed)
    run_test[test_reader_scalar_bool_false]("test_reader_scalar_bool_false", passed, failed)
    run_test[test_reader_absent_field_returns_default]("test_reader_absent_field_returns_default", passed, failed)
    run_test[test_reader_string_field]("test_reader_string_field", passed, failed)
    run_test[test_reader_string_unicode]("test_reader_string_unicode", passed, failed)
    run_test[test_reader_multi_field_table]("test_reader_multi_field_table", passed, failed)

    # Phase 5
    run_test[test_reader_vector_u8]("test_reader_vector_u8", passed, failed)
    run_test[test_reader_vector_u32]("test_reader_vector_u32", passed, failed)
    run_test[test_reader_vector_length_zero]("test_reader_vector_length_zero", passed, failed)
    run_test[test_reader_vector_of_strings]("test_reader_vector_of_strings", passed, failed)
    run_test[test_reader_nested_table]("test_reader_nested_table", passed, failed)
    run_test[test_reader_deeply_nested]("test_reader_deeply_nested", passed, failed)
    run_test[test_reader_vector_of_tables]("test_reader_vector_of_tables", passed, failed)
    run_test[test_reader_union_present]("test_reader_union_present", passed, failed)
    run_test[test_reader_union_type_zero]("test_reader_union_type_zero", passed, failed)
    run_test[test_reader_vector_bounds_check]("test_reader_vector_bounds_check", passed, failed)

    # Phase 6
    run_test[test_missing_field_default_i32]("test_missing_field_default_i32", passed, failed)
    run_test[test_missing_field_default_f64]("test_missing_field_default_f64", passed, failed)
    run_test[test_missing_string_raises]("test_missing_string_raises", passed, failed)
    run_test[test_missing_offset_raises]("test_missing_offset_raises", passed, failed)
    run_test[test_buffer_growth_boundary]("test_buffer_growth_boundary", passed, failed)
    run_test[test_buffer_growth_50_strings]("test_buffer_growth_50_strings", passed, failed)
    run_test[test_empty_string_roundtrip]("test_empty_string_roundtrip", passed, failed)
    run_test[test_empty_vector_u32]("test_empty_vector_u32", passed, failed)
    run_test[test_vtable_dedup_10_identical]("test_vtable_dedup_10_identical", passed, failed)
    run_test[test_full_composite_roundtrip]("test_full_composite_roundtrip", passed, failed)

    # Phase 7 — Adversarial / security tests
    run_test[test_adversarial_all_zeros]("test_adversarial_all_zeros", passed, failed)
    run_test[test_adversarial_all_0xff]("test_adversarial_all_0xff", passed, failed)
    run_test[test_adversarial_truncated_buffer]("test_adversarial_truncated_buffer", passed, failed)
    run_test[test_adversarial_root_past_end]("test_adversarial_root_past_end", passed, failed)
    run_test[test_adversarial_negative_vtable_pos]("test_adversarial_negative_vtable_pos", passed, failed)
    run_test[test_adversarial_string_length_oob]("test_adversarial_string_length_oob", passed, failed)
    run_test[test_adversarial_vector_count_huge]("test_adversarial_vector_count_huge", passed, failed)
    run_test[test_adversarial_vtable_size_huge]("test_adversarial_vtable_size_huge", passed, failed)
    run_test[test_adversarial_corrupt_vtable_slot]("test_adversarial_corrupt_vtable_slot", passed, failed)
    run_test[test_adversarial_self_referential_offset]("test_adversarial_self_referential_offset", passed, failed)

    # Struct vector (create_vector_structs / vec_struct_bytes)
    run_test[test_create_vector_structs_16byte]("test_create_vector_structs_16byte", passed, failed)
    run_test[test_create_vector_structs_empty]("test_create_vector_structs_empty", passed, failed)
    run_test[test_vec_struct_bytes_oob]("test_vec_struct_bytes_oob", passed, failed)

    print("\n" + String(passed) + "/" + String(passed + failed) + " passed")
    if failed > 0:
        raise Error(String(failed) + " test(s) failed")
