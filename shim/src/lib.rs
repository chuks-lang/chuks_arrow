// chuks_arrow_shim — C-ABI bridge around the `arrow-rs` crate (Apache Arrow).
//
// Phase A1 surface (v0.1):
//   - Primitive types: Int8/16/32/64, UInt8/16/32/64, Float32/64, Bool
//   - Variable-length types: Utf8, LargeUtf8, Binary, LargeBinary
//   - Null type
//   - Field, Schema (with field-level + schema-level metadata)
//   - Typed array builders (one per primitive type) with null support
//   - RecordBatch (Schema + arrays, all same length)
//   - Table (Schema + chunked arrays = list of RecordBatches)
//   - CDI export (producer side): fill caller-allocated ArrowSchema + ArrowArray
//   - CDI import (consumer side): wrap foreign-produced ArrowSchema + ArrowArray
//
// All `*mut X` handles are Box::into_raw'd; release via the matching `ar_free_*`
// function. Strings returned from the shim are `*mut c_char` (CString::into_raw)
// and must be released via `ar_free_string`.
//
// Convention for list-style parameters: comma-separated strings.
//   For typed builder values: see ar_builder_append_* functions.
//   Booleans: 1 = true, 0 = false (c_int).

use arrow::array::{
    Array, ArrayRef, BinaryArray, BooleanArray, BooleanBuilder, Date32Array, Date32Builder,
    Date64Array, Date64Builder, Decimal128Array, Decimal128Builder, Decimal256Array,
    Decimal256Builder, DictionaryArray, DurationMicrosecondArray, DurationMicrosecondBuilder,
    DurationMillisecondArray, DurationMillisecondBuilder, DurationNanosecondArray,
    DurationNanosecondBuilder, DurationSecondArray, DurationSecondBuilder, FixedSizeBinaryArray,
    FixedSizeBinaryBuilder, FixedSizeListArray, Float32Array, Float32Builder, Float64Array,
    Float64Builder, Int8Array, Int8Builder, Int16Array, Int16Builder, Int32Array, Int32Builder,
    Int64Array, Int64Builder, IntervalYearMonthArray, IntervalYearMonthBuilder, LargeBinaryArray,
    LargeBinaryBuilder, LargeListArray, LargeStringArray, LargeStringBuilder, ListArray, MapArray,
    NullArray, StringArray, StringBuilder, StructArray, Time32MillisecondArray,
    Time32MillisecondBuilder, Time64MicrosecondArray, Time64MicrosecondBuilder,
    Time64NanosecondArray, Time64NanosecondBuilder, TimestampMicrosecondArray,
    TimestampMicrosecondBuilder, TimestampMillisecondArray, TimestampMillisecondBuilder,
    TimestampNanosecondArray, TimestampNanosecondBuilder, TimestampSecondArray,
    TimestampSecondBuilder, UInt8Array, UInt8Builder, UInt16Array, UInt16Builder, UInt32Array,
    UInt32Builder, UInt64Array, UInt64Builder, UnionArray,
};
use arrow::array::{ArrayBuilder, BinaryBuilder};
use arrow::buffer::{OffsetBuffer, ScalarBuffer};
use arrow::datatypes::{i256, DataType, Field, IntervalUnit, Schema, TimeUnit, UnionFields, UnionMode};
use arrow::ffi::{from_ffi, to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow::ipc::reader::FileReader;
use arrow::ipc::writer::FileWriter;
use arrow::record_batch::RecordBatch;
use std::collections::HashMap;
// hashbrown gives us the SwissTable backing — ~1.5-2× faster than the
// std HashMap for the integer / short-string keys used in group-by /
// hash-join probes. Imported under a distinct name so std::HashMap
// stays compatible with arrow-rs APIs that consume it.
use hashbrown::HashMap as FastHashMap;
use std::ffi::{CStr, CString};
use std::fs::File;
use std::io::BufWriter;
use std::os::raw::{c_char, c_int};
use std::ptr;
use std::sync::Arc;

// ── ffi helpers ─────────────────────────────────────────────────────

#[inline]
unsafe fn cstr_to_str<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        None
    } else {
        CStr::from_ptr(p).to_str().ok()
    }
}

#[inline]
fn ret_cstr(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(c) => c.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

#[inline]
fn box_into_raw<T>(v: T) -> *mut T {
    Box::into_raw(Box::new(v))
}

unsafe fn drop_box<T>(p: *mut T) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

// Parse "key=value,key=value" into a HashMap (used for field/schema metadata).
fn parse_kv(s: &str) -> HashMap<String, String> {
    let mut m = HashMap::new();
    if s.is_empty() {
        return m;
    }
    for pair in s.split(',') {
        if let Some(eq) = pair.find('=') {
            let k = pair[..eq].trim().to_string();
            let v = pair[eq + 1..].trim().to_string();
            if !k.is_empty() {
                m.insert(k, v);
            }
        }
    }
    m
}

// Render a HashMap back to "key=value,key=value" with deterministic order
// (Arrow doesn't guarantee map order; we sort for predictable round-trip).
fn dump_kv(m: &HashMap<String, String>) -> String {
    let mut keys: Vec<&String> = m.keys().collect();
    keys.sort();
    keys.iter()
        .map(|k| format!("{}={}", k, m.get(*k).unwrap()))
        .collect::<Vec<_>>()
        .join(",")
}

// Map a type-code string to an Arrow DataType. Type codes match the
// CDI format strings where possible, plus a small extension set:
//   "c"=Int8 "s"=Int16 "i"=Int32 "l"=Int64
//   "C"=UInt8 "S"=UInt16 "I"=UInt32 "L"=UInt64
//   "f"=Float32 "g"=Float64
//   "b"=Bool
//   "u"=Utf8 "U"=LargeUtf8
//   "z"=Binary "Z"=LargeBinary
//   "n"=Null
//   "w:<n>"=FixedSizeBinary(n)
//   "d:<precision>,<scale>"=Decimal128(precision, scale)
//   "D:<precision>,<scale>"=Decimal256(precision, scale)
//   "tdD"=Date32 "tdm"=Date64
//   "ttm"=Time32(ms) "ttu"=Time64(us) "ttn"=Time64(ns)
//   "tss:<tz>" "tsm:<tz>" "tsu:<tz>" "tsn:<tz>"=Timestamp(unit,tz?)
//     (empty tz = no timezone)
//   "tDs" "tDm" "tDu" "tDn"=Duration(unit)
//   "tiM"=Interval(YearMonth)
//   "+l:<child>" "+L:<child>"=List/LargeList of child type
//   "+w:<n>,<child>"=FixedSizeList(n, child)
fn parse_dtype(code: &str) -> Option<DataType> {
    use arrow::datatypes::{IntervalUnit, TimeUnit};
    match code {
        "c" => Some(DataType::Int8),
        "s" => Some(DataType::Int16),
        "i" => Some(DataType::Int32),
        "l" => Some(DataType::Int64),
        "C" => Some(DataType::UInt8),
        "S" => Some(DataType::UInt16),
        "I" => Some(DataType::UInt32),
        "L" => Some(DataType::UInt64),
        "f" => Some(DataType::Float32),
        "g" => Some(DataType::Float64),
        "b" => Some(DataType::Boolean),
        "u" => Some(DataType::Utf8),
        "U" => Some(DataType::LargeUtf8),
        "z" => Some(DataType::Binary),
        "Z" => Some(DataType::LargeBinary),
        "n" => Some(DataType::Null),
        "tdD" => Some(DataType::Date32),
        "tdm" => Some(DataType::Date64),
        "ttm" => Some(DataType::Time32(TimeUnit::Millisecond)),
        "ttu" => Some(DataType::Time64(TimeUnit::Microsecond)),
        "ttn" => Some(DataType::Time64(TimeUnit::Nanosecond)),
        "tDs" => Some(DataType::Duration(TimeUnit::Second)),
        "tDm" => Some(DataType::Duration(TimeUnit::Millisecond)),
        "tDu" => Some(DataType::Duration(TimeUnit::Microsecond)),
        "tDn" => Some(DataType::Duration(TimeUnit::Nanosecond)),
        "tiM" => Some(DataType::Interval(IntervalUnit::YearMonth)),
        _ => {
            // Parameterized codes.
            if let Some(rest) = code.strip_prefix("w:") {
                if let Ok(n) = rest.parse::<i32>() {
                    if n > 0 {
                        return Some(DataType::FixedSizeBinary(n));
                    }
                }
                return None;
            }
            if let Some(rest) = code.strip_prefix("d:") {
                // "<precision>,<scale>"
                let mut parts = rest.split(',');
                let p = parts.next().and_then(|s| s.parse::<u8>().ok());
                let s = parts.next().and_then(|s| s.parse::<i8>().ok());
                if let (Some(p), Some(s)) = (p, s) {
                    // Decimal128 supports precision 1..=38.
                    if (1..=38).contains(&p) {
                        return Some(DataType::Decimal128(p, s));
                    }
                }
                return None;
            }
            if let Some(rest) = code.strip_prefix("D:") {
                // Decimal256: precision 1..=76
                let mut parts = rest.split(',');
                let p = parts.next().and_then(|s| s.parse::<u8>().ok());
                let s = parts.next().and_then(|s| s.parse::<i8>().ok());
                if let (Some(p), Some(s)) = (p, s) {
                    if (1..=76).contains(&p) {
                        return Some(DataType::Decimal256(p, s));
                    }
                }
                return None;
            }
            // Timestamp: "tss:<tz>" etc.
            for (prefix, unit) in [
                ("tss:", TimeUnit::Second),
                ("tsm:", TimeUnit::Millisecond),
                ("tsu:", TimeUnit::Microsecond),
                ("tsn:", TimeUnit::Nanosecond),
            ] {
                if let Some(tz) = code.strip_prefix(prefix) {
                    let tz_opt: Option<Arc<str>> = if tz.is_empty() {
                        None
                    } else {
                        Some(Arc::from(tz))
                    };
                    return Some(DataType::Timestamp(unit, tz_opt));
                }
            }
            // List / LargeList / FixedSizeList
            if let Some(child_code) = code.strip_prefix("+l:") {
                let child = parse_dtype(child_code)?;
                let f = Field::new("item", child, true);
                return Some(DataType::List(Arc::new(f)));
            }
            if let Some(child_code) = code.strip_prefix("+L:") {
                let child = parse_dtype(child_code)?;
                let f = Field::new("item", child, true);
                return Some(DataType::LargeList(Arc::new(f)));
            }
            if let Some(rest) = code.strip_prefix("+w:") {
                // "<n>,<child>"
                if let Some(comma) = rest.find(',') {
                    let n = rest[..comma].parse::<i32>().ok()?;
                    if n <= 0 {
                        return None;
                    }
                    let child = parse_dtype(&rest[comma + 1..])?;
                    let f = Field::new("item", child, true);
                    return Some(DataType::FixedSizeList(Arc::new(f), n));
                }
                return None;
            }
            // Map: "+m:<key>,<value>" — entries are a non-nullable struct
            // {"key": key_type, "value": value_type}. Keys are non-nullable.
            if let Some(rest) = code.strip_prefix("+m:") {
                if let Some(comma) = rest.find(',') {
                    let k = parse_dtype(&rest[..comma])?;
                    let v = parse_dtype(&rest[comma + 1..])?;
                    let entries = Field::new(
                        "entries",
                        DataType::Struct(
                            vec![
                                Field::new("keys", k, false),
                                Field::new("values", v, true),
                            ]
                            .into(),
                        ),
                        false,
                    );
                    return Some(DataType::Map(Arc::new(entries), false));
                }
                return None;
            }
            None
        }
    }
}

fn dtype_to_code(dt: &DataType) -> String {
    use arrow::datatypes::{IntervalUnit, TimeUnit};
    match dt {
        DataType::Int8 => "c".to_string(),
        DataType::Int16 => "s".to_string(),
        DataType::Int32 => "i".to_string(),
        DataType::Int64 => "l".to_string(),
        DataType::UInt8 => "C".to_string(),
        DataType::UInt16 => "S".to_string(),
        DataType::UInt32 => "I".to_string(),
        DataType::UInt64 => "L".to_string(),
        DataType::Float32 => "f".to_string(),
        DataType::Float64 => "g".to_string(),
        DataType::Boolean => "b".to_string(),
        DataType::Utf8 => "u".to_string(),
        DataType::LargeUtf8 => "U".to_string(),
        DataType::Binary => "z".to_string(),
        DataType::LargeBinary => "Z".to_string(),
        DataType::Null => "n".to_string(),
        DataType::FixedSizeBinary(n) => format!("w:{}", n),
        DataType::Decimal128(p, s) => format!("d:{},{}", p, s),
        DataType::Decimal256(p, s) => format!("D:{},{}", p, s),
        DataType::Date32 => "tdD".to_string(),
        DataType::Date64 => "tdm".to_string(),
        DataType::Time32(TimeUnit::Millisecond) => "ttm".to_string(),
        DataType::Time64(TimeUnit::Microsecond) => "ttu".to_string(),
        DataType::Time64(TimeUnit::Nanosecond) => "ttn".to_string(),
        DataType::Duration(TimeUnit::Second) => "tDs".to_string(),
        DataType::Duration(TimeUnit::Millisecond) => "tDm".to_string(),
        DataType::Duration(TimeUnit::Microsecond) => "tDu".to_string(),
        DataType::Duration(TimeUnit::Nanosecond) => "tDn".to_string(),
        DataType::Interval(IntervalUnit::YearMonth) => "tiM".to_string(),
        DataType::Timestamp(unit, tz) => {
            let u = match unit {
                TimeUnit::Second => "tss:",
                TimeUnit::Millisecond => "tsm:",
                TimeUnit::Microsecond => "tsu:",
                TimeUnit::Nanosecond => "tsn:",
            };
            let z: &str = tz.as_ref().map(|s| s.as_ref()).unwrap_or("");
            format!("{}{}", u, z)
        }
        DataType::List(f) => format!("+l:{}", dtype_to_code(f.data_type())),
        DataType::LargeList(f) => format!("+L:{}", dtype_to_code(f.data_type())),
        DataType::FixedSizeList(f, n) => format!("+w:{},{}", n, dtype_to_code(f.data_type())),
        DataType::Struct(_) => "+s".to_string(),
        DataType::Dictionary(k, v) => format!("+d:{},{}", dtype_to_code(k), dtype_to_code(v)),
        DataType::Map(entries, _sorted) => {
            // entries is a Struct{keys, values}; pull out child types.
            if let DataType::Struct(fields) = entries.data_type() {
                if fields.len() == 2 {
                    return format!(
                        "+m:{},{}",
                        dtype_to_code(fields[0].data_type()),
                        dtype_to_code(fields[1].data_type())
                    );
                }
            }
            "+m".to_string()
        }
        DataType::Union(_, mode) => match mode {
            UnionMode::Sparse => "+us".to_string(),
            UnionMode::Dense => "+ud".to_string(),
        },
        _ => "?".to_string(),
    }
}

// ── Field / Schema ──────────────────────────────────────────────────

#[no_mangle]
pub extern "C" fn ar_field_new(
    name: *const c_char,
    type_code: *const c_char,
    nullable: c_int,
    metadata_kv: *const c_char,
) -> *mut Field {
    let n = match unsafe { cstr_to_str(name) } {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let tc = match unsafe { cstr_to_str(type_code) } {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let dt = match parse_dtype(tc) {
        Some(d) => d,
        None => return ptr::null_mut(),
    };
    let mut f = Field::new(n, dt, nullable != 0);
    if let Some(kv) = unsafe { cstr_to_str(metadata_kv) } {
        let m = parse_kv(kv);
        if !m.is_empty() {
            f = f.with_metadata(m);
        }
    }
    box_into_raw(f)
}

#[no_mangle]
pub unsafe extern "C" fn ar_field_name(f: *const Field) -> *mut c_char {
    if f.is_null() {
        return ptr::null_mut();
    }
    ret_cstr((*f).name().clone())
}

#[no_mangle]
pub unsafe extern "C" fn ar_field_type_code(f: *const Field) -> *mut c_char {
    if f.is_null() {
        return ptr::null_mut();
    }
    ret_cstr(dtype_to_code((*f).data_type()).to_string())
}

#[no_mangle]
pub unsafe extern "C" fn ar_field_nullable(f: *const Field) -> c_int {
    if f.is_null() {
        return 0;
    }
    if (*f).is_nullable() {
        1
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_field_metadata_kv(f: *const Field) -> *mut c_char {
    if f.is_null() {
        return ret_cstr(String::new());
    }
    ret_cstr(dump_kv((*f).metadata()))
}

#[no_mangle]
pub unsafe extern "C" fn ar_free_field(p: *mut Field) {
    drop_box(p);
}

// Schema is a thin wrapper holding an `Arc<Schema>`. The shim consistently
// hands out `Arc<Schema>` because RecordBatch needs it.
pub struct SchemaHandle {
    inner: Arc<Schema>,
}

// Builder pattern (avoids passing a pointer array across FFI). Caller:
//   sb = ar_schema_builder_new()
//   for each field: ar_schema_builder_add_field(sb, field_handle)
//   s = ar_schema_builder_finish(sb, metadata_kv) -- consumes builder
pub struct SchemaBuilderHandle {
    fields: Vec<Field>,
}

#[no_mangle]
pub extern "C" fn ar_schema_builder_new() -> *mut SchemaBuilderHandle {
    box_into_raw(SchemaBuilderHandle { fields: Vec::new() })
}

#[no_mangle]
pub unsafe extern "C" fn ar_schema_builder_add_field(
    sb: *mut SchemaBuilderHandle,
    f: *const Field,
) -> c_int {
    if sb.is_null() || f.is_null() {
        return -1;
    }
    (*sb).fields.push((*f).clone());
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_schema_builder_finish(
    sb: *mut SchemaBuilderHandle,
    metadata_kv: *const c_char,
) -> *mut SchemaHandle {
    if sb.is_null() {
        return ptr::null_mut();
    }
    let owned: Box<SchemaBuilderHandle> = Box::from_raw(sb);
    let mut s = Schema::new(owned.fields);
    if let Some(kv) = cstr_to_str(metadata_kv) {
        let m = parse_kv(kv);
        if !m.is_empty() {
            s = s.with_metadata(m);
        }
    }
    box_into_raw(SchemaHandle { inner: Arc::new(s) })
}

#[no_mangle]
pub unsafe extern "C" fn ar_free_schema_builder(p: *mut SchemaBuilderHandle) {
    drop_box(p);
}

#[no_mangle]
pub unsafe extern "C" fn ar_schema_n_fields(s: *const SchemaHandle) -> c_int {
    if s.is_null() {
        return 0;
    }
    (*s).inner.fields().len() as c_int
}

#[no_mangle]
pub unsafe extern "C" fn ar_schema_field_name(s: *const SchemaHandle, i: c_int) -> *mut c_char {
    if s.is_null() || i < 0 {
        return ptr::null_mut();
    }
    let fields = (*s).inner.fields();
    if (i as usize) >= fields.len() {
        return ptr::null_mut();
    }
    ret_cstr(fields[i as usize].name().clone())
}

#[no_mangle]
pub unsafe extern "C" fn ar_schema_field_type_code(
    s: *const SchemaHandle,
    i: c_int,
) -> *mut c_char {
    if s.is_null() || i < 0 {
        return ptr::null_mut();
    }
    let fields = (*s).inner.fields();
    if (i as usize) >= fields.len() {
        return ptr::null_mut();
    }
    ret_cstr(dtype_to_code(fields[i as usize].data_type()).to_string())
}

#[no_mangle]
pub unsafe extern "C" fn ar_schema_field_nullable(s: *const SchemaHandle, i: c_int) -> c_int {
    if s.is_null() || i < 0 {
        return 0;
    }
    let fields = (*s).inner.fields();
    if (i as usize) >= fields.len() {
        return 0;
    }
    if fields[i as usize].is_nullable() {
        1
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_schema_metadata_kv(s: *const SchemaHandle) -> *mut c_char {
    if s.is_null() {
        return ret_cstr(String::new());
    }
    ret_cstr(dump_kv((*s).inner.metadata()))
}

#[no_mangle]
pub unsafe extern "C" fn ar_free_schema(p: *mut SchemaHandle) {
    drop_box(p);
}

// ── Array builders ──────────────────────────────────────────────────
//
// A builder is a type-erased state machine. We allocate one of the
// concrete arrow-rs builders behind an `ArrayBuilder` trait object,
// pick the right append/append_null path by inspecting the builder's
// data_type() (the trait gives us that for free).
//
// Calling `ar_builder_finish` consumes the builder and returns an
// `ArrayRef` (boxed via Arc<dyn Array>). After finish, further append
// calls panic.

pub struct BuilderHandle {
    inner: Box<dyn ArrayBuilder>,
    dtype: DataType,
}

#[no_mangle]
pub extern "C" fn ar_builder_new(type_code: *const c_char, capacity: c_int) -> *mut BuilderHandle {
    let tc = match unsafe { cstr_to_str(type_code) } {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let dt = match parse_dtype(tc) {
        Some(d) => d,
        None => return ptr::null_mut(),
    };
    let cap = if capacity < 0 { 0 } else { capacity as usize };
    let b: Box<dyn ArrayBuilder> = match &dt {
        DataType::Int8 => Box::new(Int8Builder::with_capacity(cap)),
        DataType::Int16 => Box::new(Int16Builder::with_capacity(cap)),
        DataType::Int32 => Box::new(Int32Builder::with_capacity(cap)),
        DataType::Int64 => Box::new(Int64Builder::with_capacity(cap)),
        DataType::UInt8 => Box::new(UInt8Builder::with_capacity(cap)),
        DataType::UInt16 => Box::new(UInt16Builder::with_capacity(cap)),
        DataType::UInt32 => Box::new(UInt32Builder::with_capacity(cap)),
        DataType::UInt64 => Box::new(UInt64Builder::with_capacity(cap)),
        DataType::Float32 => Box::new(Float32Builder::with_capacity(cap)),
        DataType::Float64 => Box::new(Float64Builder::with_capacity(cap)),
        DataType::Boolean => Box::new(BooleanBuilder::with_capacity(cap)),
        DataType::Utf8 => Box::new(StringBuilder::with_capacity(cap, cap * 8)),
        DataType::LargeUtf8 => Box::new(LargeStringBuilder::with_capacity(cap, cap * 8)),
        DataType::Binary => Box::new(BinaryBuilder::with_capacity(cap, cap * 8)),
        DataType::LargeBinary => Box::new(LargeBinaryBuilder::with_capacity(cap, cap * 8)),
        DataType::FixedSizeBinary(n) => {
            Box::new(FixedSizeBinaryBuilder::with_capacity(cap, *n))
        }
        DataType::Decimal128(p, s) => {
            // arrow-rs returns a Result here because precision/scale must validate.
            match Decimal128Builder::with_capacity(cap).with_precision_and_scale(*p, *s) {
                Ok(b) => Box::new(b),
                Err(_) => return ptr::null_mut(),
            }
        }
        DataType::Decimal256(p, s) => {
            match Decimal256Builder::with_capacity(cap).with_precision_and_scale(*p, *s) {
                Ok(b) => Box::new(b),
                Err(_) => return ptr::null_mut(),
            }
        }
        DataType::Date32 => Box::new(Date32Builder::with_capacity(cap)),
        DataType::Date64 => Box::new(Date64Builder::with_capacity(cap)),
        DataType::Time32(TimeUnit::Millisecond) => Box::new(Time32MillisecondBuilder::with_capacity(cap)),
        DataType::Time64(TimeUnit::Microsecond) => Box::new(Time64MicrosecondBuilder::with_capacity(cap)),
        DataType::Time64(TimeUnit::Nanosecond) => Box::new(Time64NanosecondBuilder::with_capacity(cap)),
        DataType::Duration(TimeUnit::Second) => Box::new(DurationSecondBuilder::with_capacity(cap)),
        DataType::Duration(TimeUnit::Millisecond) => Box::new(DurationMillisecondBuilder::with_capacity(cap)),
        DataType::Duration(TimeUnit::Microsecond) => Box::new(DurationMicrosecondBuilder::with_capacity(cap)),
        DataType::Duration(TimeUnit::Nanosecond) => Box::new(DurationNanosecondBuilder::with_capacity(cap)),
        DataType::Interval(IntervalUnit::YearMonth) => Box::new(IntervalYearMonthBuilder::with_capacity(cap)),
        DataType::Timestamp(unit, tz) => {
            let tz_clone = tz.clone();
            match unit {
                TimeUnit::Second => Box::new(TimestampSecondBuilder::with_capacity(cap).with_timezone_opt(tz_clone)),
                TimeUnit::Millisecond => Box::new(TimestampMillisecondBuilder::with_capacity(cap).with_timezone_opt(tz_clone)),
                TimeUnit::Microsecond => Box::new(TimestampMicrosecondBuilder::with_capacity(cap).with_timezone_opt(tz_clone)),
                TimeUnit::Nanosecond => Box::new(TimestampNanosecondBuilder::with_capacity(cap).with_timezone_opt(tz_clone)),
            }
        }
        DataType::Null => return ptr::null_mut(), // null arrays built differently
        _ => return ptr::null_mut(),
    };
    box_into_raw(BuilderHandle { inner: b, dtype: dt })
}

// ── append_int: covers Int8..Int64, UInt8..UInt64, Bool (0/1) ──────
#[no_mangle]
pub unsafe extern "C" fn ar_builder_append_int(h: *mut BuilderHandle, v: i64) -> c_int {
    if h.is_null() {
        return -1;
    }
    let dt = (*h).dtype.clone();
    let b = &mut (*h).inner;
    match dt {
        DataType::Int8 => b.as_any_mut().downcast_mut::<Int8Builder>().unwrap().append_value(v as i8),
        DataType::Int16 => b.as_any_mut().downcast_mut::<Int16Builder>().unwrap().append_value(v as i16),
        DataType::Int32 => b.as_any_mut().downcast_mut::<Int32Builder>().unwrap().append_value(v as i32),
        DataType::Int64 => b.as_any_mut().downcast_mut::<Int64Builder>().unwrap().append_value(v),
        DataType::UInt8 => b.as_any_mut().downcast_mut::<UInt8Builder>().unwrap().append_value(v as u8),
        DataType::UInt16 => b.as_any_mut().downcast_mut::<UInt16Builder>().unwrap().append_value(v as u16),
        DataType::UInt32 => b.as_any_mut().downcast_mut::<UInt32Builder>().unwrap().append_value(v as u32),
        DataType::UInt64 => b.as_any_mut().downcast_mut::<UInt64Builder>().unwrap().append_value(v as u64),
        DataType::Boolean => b.as_any_mut().downcast_mut::<BooleanBuilder>().unwrap().append_value(v != 0),
        DataType::Date32 => b.as_any_mut().downcast_mut::<Date32Builder>().unwrap().append_value(v as i32),
        DataType::Date64 => b.as_any_mut().downcast_mut::<Date64Builder>().unwrap().append_value(v),
        DataType::Time32(TimeUnit::Millisecond) => b.as_any_mut().downcast_mut::<Time32MillisecondBuilder>().unwrap().append_value(v as i32),
        DataType::Time64(TimeUnit::Microsecond) => b.as_any_mut().downcast_mut::<Time64MicrosecondBuilder>().unwrap().append_value(v),
        DataType::Time64(TimeUnit::Nanosecond) => b.as_any_mut().downcast_mut::<Time64NanosecondBuilder>().unwrap().append_value(v),
        DataType::Duration(TimeUnit::Second) => b.as_any_mut().downcast_mut::<DurationSecondBuilder>().unwrap().append_value(v),
        DataType::Duration(TimeUnit::Millisecond) => b.as_any_mut().downcast_mut::<DurationMillisecondBuilder>().unwrap().append_value(v),
        DataType::Duration(TimeUnit::Microsecond) => b.as_any_mut().downcast_mut::<DurationMicrosecondBuilder>().unwrap().append_value(v),
        DataType::Duration(TimeUnit::Nanosecond) => b.as_any_mut().downcast_mut::<DurationNanosecondBuilder>().unwrap().append_value(v),
        DataType::Interval(IntervalUnit::YearMonth) => b.as_any_mut().downcast_mut::<IntervalYearMonthBuilder>().unwrap().append_value(v as i32),
        DataType::Timestamp(unit, _) => match unit {
            TimeUnit::Second => b.as_any_mut().downcast_mut::<TimestampSecondBuilder>().unwrap().append_value(v),
            TimeUnit::Millisecond => b.as_any_mut().downcast_mut::<TimestampMillisecondBuilder>().unwrap().append_value(v),
            TimeUnit::Microsecond => b.as_any_mut().downcast_mut::<TimestampMicrosecondBuilder>().unwrap().append_value(v),
            TimeUnit::Nanosecond => b.as_any_mut().downcast_mut::<TimestampNanosecondBuilder>().unwrap().append_value(v),
        },
        _ => return -2,
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_builder_append_float(h: *mut BuilderHandle, v: f64) -> c_int {
    if h.is_null() {
        return -1;
    }
    let dt = (*h).dtype.clone();
    let b = &mut (*h).inner;
    match dt {
        DataType::Float32 => b.as_any_mut().downcast_mut::<Float32Builder>().unwrap().append_value(v as f32),
        DataType::Float64 => b.as_any_mut().downcast_mut::<Float64Builder>().unwrap().append_value(v),
        _ => return -2,
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_builder_append_string(
    h: *mut BuilderHandle,
    s: *const c_char,
) -> c_int {
    if h.is_null() {
        return -1;
    }
    let v = match cstr_to_str(s) {
        Some(v) => v,
        None => return -3,
    };
    let dt = (*h).dtype.clone();
    let b = &mut (*h).inner;
    match dt {
        DataType::Utf8 => {
            b.as_any_mut().downcast_mut::<StringBuilder>().unwrap().append_value(v)
        }
        DataType::LargeUtf8 => b
            .as_any_mut()
            .downcast_mut::<LargeStringBuilder>()
            .unwrap()
            .append_value(v),
        _ => return -2,
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_builder_append_bytes(
    h: *mut BuilderHandle,
    data: *const u8,
    len: c_int,
) -> c_int {
    if h.is_null() || len < 0 {
        return -1;
    }
    let slice = if data.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(data, len as usize)
    };
    let dt = (*h).dtype.clone();
    let b = &mut (*h).inner;
    match dt {
        DataType::Binary => b
            .as_any_mut()
            .downcast_mut::<BinaryBuilder>()
            .unwrap()
            .append_value(slice),
        DataType::LargeBinary => b
            .as_any_mut()
            .downcast_mut::<LargeBinaryBuilder>()
            .unwrap()
            .append_value(slice),
        DataType::FixedSizeBinary(n) => {
            if slice.len() != n as usize {
                return -3;
            }
            let fb = b
                .as_any_mut()
                .downcast_mut::<FixedSizeBinaryBuilder>()
                .unwrap();
            if fb.append_value(slice).is_err() {
                return -4;
            }
        }
        _ => return -2,
    }
    0
}

// ── Bulk append: one FFI call per N values ─────────────────────────
// `data` points to a contiguous buffer of N int64 / float64 values
// (caller-owned). For integer builders narrower than i64 we down-cast.
#[no_mangle]
pub unsafe extern "C" fn ar_builder_append_int64_slice(
    h: *mut BuilderHandle,
    data: *const i64,
    len: c_int,
) -> c_int {
    if h.is_null() || data.is_null() || len < 0 {
        return -1;
    }
    let n = len as usize;
    let src = std::slice::from_raw_parts(data, n);
    let dt = (*h).dtype.clone();
    let b = &mut (*h).inner;
    match dt {
        DataType::Int64 => {
            b.as_any_mut()
                .downcast_mut::<Int64Builder>()
                .unwrap()
                .append_slice(src);
        }
        DataType::Int32 => {
            let dst = b.as_any_mut().downcast_mut::<Int32Builder>().unwrap();
            for &v in src { dst.append_value(v as i32); }
        }
        DataType::Int16 => {
            let dst = b.as_any_mut().downcast_mut::<Int16Builder>().unwrap();
            for &v in src { dst.append_value(v as i16); }
        }
        DataType::Int8 => {
            let dst = b.as_any_mut().downcast_mut::<Int8Builder>().unwrap();
            for &v in src { dst.append_value(v as i8); }
        }
        DataType::UInt64 => {
            let dst = b.as_any_mut().downcast_mut::<UInt64Builder>().unwrap();
            for &v in src { dst.append_value(v as u64); }
        }
        DataType::UInt32 => {
            let dst = b.as_any_mut().downcast_mut::<UInt32Builder>().unwrap();
            for &v in src { dst.append_value(v as u32); }
        }
        DataType::UInt16 => {
            let dst = b.as_any_mut().downcast_mut::<UInt16Builder>().unwrap();
            for &v in src { dst.append_value(v as u16); }
        }
        DataType::UInt8 => {
            let dst = b.as_any_mut().downcast_mut::<UInt8Builder>().unwrap();
            for &v in src { dst.append_value(v as u8); }
        }
        DataType::Boolean => {
            let dst = b.as_any_mut().downcast_mut::<BooleanBuilder>().unwrap();
            for &v in src { dst.append_value(v != 0); }
        }
        _ => return -2,
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_builder_append_float64_slice(
    h: *mut BuilderHandle,
    data: *const f64,
    len: c_int,
) -> c_int {
    if h.is_null() || data.is_null() || len < 0 {
        return -1;
    }
    let n = len as usize;
    let src = std::slice::from_raw_parts(data, n);
    let dt = (*h).dtype.clone();
    let b = &mut (*h).inner;
    match dt {
        DataType::Float64 => {
            b.as_any_mut()
                .downcast_mut::<Float64Builder>()
                .unwrap()
                .append_slice(src);
        }
        DataType::Float32 => {
            let dst = b.as_any_mut().downcast_mut::<Float32Builder>().unwrap();
            for &v in src { dst.append_value(v as f32); }
        }
        _ => return -2,
    }
    0
}

// Bulk-append a native f32 slice (no f64 detour) into a Float32 (or Float64)
// column. The zero-copy input side of the f32 tensor path: the caller passes a
// contiguous f32 buffer pointer straight through.
#[no_mangle]
pub unsafe extern "C" fn ar_builder_append_float32_slice(
    h: *mut BuilderHandle,
    data: *const f32,
    len: c_int,
) -> c_int {
    if h.is_null() || data.is_null() || len < 0 {
        return -1;
    }
    let n = len as usize;
    let src = std::slice::from_raw_parts(data, n);
    let dt = (*h).dtype.clone();
    let b = &mut (*h).inner;
    match dt {
        DataType::Float32 => {
            b.as_any_mut()
                .downcast_mut::<Float32Builder>()
                .unwrap()
                .append_slice(src);
        }
        DataType::Float64 => {
            let dst = b.as_any_mut().downcast_mut::<Float64Builder>().unwrap();
            for &v in src { dst.append_value(v as f64); }
        }
        _ => return -2,
    }
    0
}

// Bulk-append a packed UTF-8 column.
// `offsets` is a *const i32 buffer of `count+1` entries giving byte
// ranges into `bytes` (Arrow-style: offsets[i]..offsets[i+1] for value i).
// `bytes` is the concatenated UTF-8 payload; `total_bytes` is its length.
// One FFI call regardless of count.
#[no_mangle]
pub unsafe extern "C" fn ar_builder_append_utf8_slice(
    h: *mut BuilderHandle,
    offsets: *const i32,
    count: c_int,
    bytes: *const u8,
    total_bytes: c_int,
) -> c_int {
    if h.is_null() || offsets.is_null() || count < 0 || total_bytes < 0 {
        return -1;
    }
    let n = count as usize;
    let tb = total_bytes as usize;
    let off = std::slice::from_raw_parts(offsets, n + 1);
    let bs = if bytes.is_null() || tb == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(bytes, tb)
    };
    let dt = (*h).dtype.clone();
    let b = &mut (*h).inner;
    match dt {
        DataType::Utf8 => {
            let sb = b.as_any_mut().downcast_mut::<StringBuilder>().unwrap();
            for i in 0..n {
                let s_start = off[i] as usize;
                let s_end = off[i + 1] as usize;
                if s_start > s_end || s_end > tb { return -3; }
                let slice = &bs[s_start..s_end];
                let s = match std::str::from_utf8(slice) {
                    Ok(v) => v,
                    Err(_) => return -4,
                };
                sb.append_value(s);
            }
        }
        DataType::LargeUtf8 => {
            let sb = b.as_any_mut().downcast_mut::<LargeStringBuilder>().unwrap();
            for i in 0..n {
                let s_start = off[i] as usize;
                let s_end = off[i + 1] as usize;
                if s_start > s_end || s_end > tb { return -3; }
                let slice = &bs[s_start..s_end];
                let s = match std::str::from_utf8(slice) {
                    Ok(v) => v,
                    Err(_) => return -4,
                };
                sb.append_value(s);
            }
        }
        _ => return -2,
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_builder_append_null(h: *mut BuilderHandle) -> c_int {
    if h.is_null() {
        return -1;
    }
    let dt = (*h).dtype.clone();
    let b = &mut (*h).inner;
    match dt {
        DataType::Int8 => b.as_any_mut().downcast_mut::<Int8Builder>().unwrap().append_null(),
        DataType::Int16 => b.as_any_mut().downcast_mut::<Int16Builder>().unwrap().append_null(),
        DataType::Int32 => b.as_any_mut().downcast_mut::<Int32Builder>().unwrap().append_null(),
        DataType::Int64 => b.as_any_mut().downcast_mut::<Int64Builder>().unwrap().append_null(),
        DataType::UInt8 => b.as_any_mut().downcast_mut::<UInt8Builder>().unwrap().append_null(),
        DataType::UInt16 => b.as_any_mut().downcast_mut::<UInt16Builder>().unwrap().append_null(),
        DataType::UInt32 => b.as_any_mut().downcast_mut::<UInt32Builder>().unwrap().append_null(),
        DataType::UInt64 => b.as_any_mut().downcast_mut::<UInt64Builder>().unwrap().append_null(),
        DataType::Float32 => b.as_any_mut().downcast_mut::<Float32Builder>().unwrap().append_null(),
        DataType::Float64 => b.as_any_mut().downcast_mut::<Float64Builder>().unwrap().append_null(),
        DataType::Boolean => b.as_any_mut().downcast_mut::<BooleanBuilder>().unwrap().append_null(),
        DataType::Utf8 => b.as_any_mut().downcast_mut::<StringBuilder>().unwrap().append_null(),
        DataType::LargeUtf8 => b.as_any_mut().downcast_mut::<LargeStringBuilder>().unwrap().append_null(),
        DataType::Binary => b.as_any_mut().downcast_mut::<BinaryBuilder>().unwrap().append_null(),
        DataType::LargeBinary => b.as_any_mut().downcast_mut::<LargeBinaryBuilder>().unwrap().append_null(),
        DataType::FixedSizeBinary(_) => b.as_any_mut().downcast_mut::<FixedSizeBinaryBuilder>().unwrap().append_null(),
        DataType::Decimal128(_, _) => b.as_any_mut().downcast_mut::<Decimal128Builder>().unwrap().append_null(),
        DataType::Decimal256(_, _) => b.as_any_mut().downcast_mut::<Decimal256Builder>().unwrap().append_null(),
        DataType::Date32 => b.as_any_mut().downcast_mut::<Date32Builder>().unwrap().append_null(),
        DataType::Date64 => b.as_any_mut().downcast_mut::<Date64Builder>().unwrap().append_null(),
        DataType::Time32(TimeUnit::Millisecond) => b.as_any_mut().downcast_mut::<Time32MillisecondBuilder>().unwrap().append_null(),
        DataType::Time64(TimeUnit::Microsecond) => b.as_any_mut().downcast_mut::<Time64MicrosecondBuilder>().unwrap().append_null(),
        DataType::Time64(TimeUnit::Nanosecond) => b.as_any_mut().downcast_mut::<Time64NanosecondBuilder>().unwrap().append_null(),
        DataType::Duration(TimeUnit::Second) => b.as_any_mut().downcast_mut::<DurationSecondBuilder>().unwrap().append_null(),
        DataType::Duration(TimeUnit::Millisecond) => b.as_any_mut().downcast_mut::<DurationMillisecondBuilder>().unwrap().append_null(),
        DataType::Duration(TimeUnit::Microsecond) => b.as_any_mut().downcast_mut::<DurationMicrosecondBuilder>().unwrap().append_null(),
        DataType::Duration(TimeUnit::Nanosecond) => b.as_any_mut().downcast_mut::<DurationNanosecondBuilder>().unwrap().append_null(),
        DataType::Interval(IntervalUnit::YearMonth) => b.as_any_mut().downcast_mut::<IntervalYearMonthBuilder>().unwrap().append_null(),
        DataType::Timestamp(unit, _) => match unit {
            TimeUnit::Second => b.as_any_mut().downcast_mut::<TimestampSecondBuilder>().unwrap().append_null(),
            TimeUnit::Millisecond => b.as_any_mut().downcast_mut::<TimestampMillisecondBuilder>().unwrap().append_null(),
            TimeUnit::Microsecond => b.as_any_mut().downcast_mut::<TimestampMicrosecondBuilder>().unwrap().append_null(),
            TimeUnit::Nanosecond => b.as_any_mut().downcast_mut::<TimestampNanosecondBuilder>().unwrap().append_null(),
        },
        _ => return -2,
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_builder_len(h: *const BuilderHandle) -> c_int {
    if h.is_null() {
        return 0;
    }
    (*h).inner.len() as c_int
}

#[no_mangle]
pub unsafe extern "C" fn ar_builder_finish(h: *mut BuilderHandle) -> *mut ArrayHandle {
    if h.is_null() {
        return ptr::null_mut();
    }
    let mut owned: Box<BuilderHandle> = Box::from_raw(h);
    let arr: ArrayRef = owned.inner.finish();
    box_into_raw(ArrayHandle { inner: arr })
}

#[no_mangle]
pub unsafe extern "C" fn ar_free_builder(h: *mut BuilderHandle) {
    drop_box(h);
}

// ── Array (immutable, post-finish) ─────────────────────────────────

pub struct ArrayHandle {
    inner: ArrayRef,
}

// Build a Null array of given length without going through a builder.
#[no_mangle]
pub extern "C" fn ar_array_null(len: c_int) -> *mut ArrayHandle {
    if len < 0 {
        return ptr::null_mut();
    }
    let a: ArrayRef = Arc::new(NullArray::new(len as usize));
    box_into_raw(ArrayHandle { inner: a })
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_len(a: *const ArrayHandle) -> c_int {
    if a.is_null() {
        return 0;
    }
    (*a).inner.len() as c_int
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_null_count(a: *const ArrayHandle) -> c_int {
    if a.is_null() {
        return 0;
    }
    (*a).inner.null_count() as c_int
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_type_code(a: *const ArrayHandle) -> *mut c_char {
    if a.is_null() {
        return ptr::null_mut();
    }
    ret_cstr(dtype_to_code((*a).inner.data_type()).to_string())
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_is_null(a: *const ArrayHandle, i: c_int) -> c_int {
    if a.is_null() || i < 0 {
        return 1;
    }
    let arr = &(*a).inner;
    if (i as usize) >= arr.len() {
        return 1;
    }
    if arr.is_null(i as usize) {
        1
    } else {
        0
    }
}

// Typed value getters. Caller checks null first via ar_array_is_null.
#[no_mangle]
pub unsafe extern "C" fn ar_array_get_int(
    a: *const ArrayHandle,
    i: c_int,
    out: *mut i64,
) -> c_int {
    if a.is_null() || i < 0 || out.is_null() {
        return -1;
    }
    let arr = &(*a).inner;
    if (i as usize) >= arr.len() {
        return -1;
    }
    let idx = i as usize;
    match arr.data_type() {
        DataType::Int8 => *out = arr.as_any().downcast_ref::<Int8Array>().unwrap().value(idx) as i64,
        DataType::Int16 => *out = arr.as_any().downcast_ref::<Int16Array>().unwrap().value(idx) as i64,
        DataType::Int32 => *out = arr.as_any().downcast_ref::<Int32Array>().unwrap().value(idx) as i64,
        DataType::Int64 => *out = arr.as_any().downcast_ref::<Int64Array>().unwrap().value(idx),
        DataType::UInt8 => *out = arr.as_any().downcast_ref::<UInt8Array>().unwrap().value(idx) as i64,
        DataType::UInt16 => *out = arr.as_any().downcast_ref::<UInt16Array>().unwrap().value(idx) as i64,
        DataType::UInt32 => *out = arr.as_any().downcast_ref::<UInt32Array>().unwrap().value(idx) as i64,
        DataType::UInt64 => *out = arr.as_any().downcast_ref::<UInt64Array>().unwrap().value(idx) as i64,
        DataType::Boolean => {
            *out = if arr.as_any().downcast_ref::<BooleanArray>().unwrap().value(idx) {
                1
            } else {
                0
            }
        }
        DataType::Date32 => *out = arr.as_any().downcast_ref::<Date32Array>().unwrap().value(idx) as i64,
        DataType::Date64 => *out = arr.as_any().downcast_ref::<Date64Array>().unwrap().value(idx),
        DataType::Time32(TimeUnit::Millisecond) => *out = arr.as_any().downcast_ref::<Time32MillisecondArray>().unwrap().value(idx) as i64,
        DataType::Time64(TimeUnit::Microsecond) => *out = arr.as_any().downcast_ref::<Time64MicrosecondArray>().unwrap().value(idx),
        DataType::Time64(TimeUnit::Nanosecond) => *out = arr.as_any().downcast_ref::<Time64NanosecondArray>().unwrap().value(idx),
        DataType::Duration(TimeUnit::Second) => *out = arr.as_any().downcast_ref::<DurationSecondArray>().unwrap().value(idx),
        DataType::Duration(TimeUnit::Millisecond) => *out = arr.as_any().downcast_ref::<DurationMillisecondArray>().unwrap().value(idx),
        DataType::Duration(TimeUnit::Microsecond) => *out = arr.as_any().downcast_ref::<DurationMicrosecondArray>().unwrap().value(idx),
        DataType::Duration(TimeUnit::Nanosecond) => *out = arr.as_any().downcast_ref::<DurationNanosecondArray>().unwrap().value(idx),
        DataType::Interval(IntervalUnit::YearMonth) => *out = arr.as_any().downcast_ref::<IntervalYearMonthArray>().unwrap().value(idx) as i64,
        DataType::Timestamp(unit, _) => match unit {
            TimeUnit::Second => *out = arr.as_any().downcast_ref::<TimestampSecondArray>().unwrap().value(idx),
            TimeUnit::Millisecond => *out = arr.as_any().downcast_ref::<TimestampMillisecondArray>().unwrap().value(idx),
            TimeUnit::Microsecond => *out = arr.as_any().downcast_ref::<TimestampMicrosecondArray>().unwrap().value(idx),
            TimeUnit::Nanosecond => *out = arr.as_any().downcast_ref::<TimestampNanosecondArray>().unwrap().value(idx),
        },
        _ => return -2,
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_get_float(
    a: *const ArrayHandle,
    i: c_int,
    out: *mut f64,
) -> c_int {
    if a.is_null() || i < 0 || out.is_null() {
        return -1;
    }
    let arr = &(*a).inner;
    if (i as usize) >= arr.len() {
        return -1;
    }
    let idx = i as usize;
    match arr.data_type() {
        DataType::Float32 => {
            *out = arr.as_any().downcast_ref::<Float32Array>().unwrap().value(idx) as f64
        }
        DataType::Float64 => {
            *out = arr.as_any().downcast_ref::<Float64Array>().unwrap().value(idx)
        }
        _ => return -2,
    }
    0
}

// Raw pointer to a Float32 array's contiguous values buffer (offset-adjusted:
// arrow-rs `values()[i] == value(i)`). Zero-copy output side of the f32 tensor
// path — the caller borrows this for the length reported by ar_array_len while
// the array is kept alive. Returns null for non-Float32 arrays.
#[no_mangle]
pub unsafe extern "C" fn ar_array_values_f32(a: *const ArrayHandle) -> *const f32 {
    if a.is_null() {
        return ptr::null();
    }
    let arr = &(*a).inner;
    match arr.data_type() {
        DataType::Float32 => arr
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap()
            .values()
            .as_ptr(),
        _ => ptr::null(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_get_string(
    a: *const ArrayHandle,
    i: c_int,
) -> *mut c_char {
    if a.is_null() || i < 0 {
        return ptr::null_mut();
    }
    let arr = &(*a).inner;
    if (i as usize) >= arr.len() {
        return ptr::null_mut();
    }
    let idx = i as usize;
    let s: String = match arr.data_type() {
        DataType::Utf8 => arr.as_any().downcast_ref::<StringArray>().unwrap().value(idx).to_string(),
        DataType::LargeUtf8 => arr
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .unwrap()
            .value(idx)
            .to_string(),
        _ => return ptr::null_mut(),
    };
    ret_cstr(s)
}

// Returns the byte length on success (>=0) and copies bytes into `out` if
// the caller has provided a buffer large enough. If `out` is NULL, returns
// the length without copying (so the caller can size the buffer then call
// again).
#[no_mangle]
pub unsafe extern "C" fn ar_array_get_bytes(
    a: *const ArrayHandle,
    i: c_int,
    out: *mut u8,
    out_cap: c_int,
) -> c_int {
    if a.is_null() || i < 0 {
        return -1;
    }
    let arr = &(*a).inner;
    if (i as usize) >= arr.len() {
        return -1;
    }
    let idx = i as usize;
    let bytes: &[u8] = match arr.data_type() {
        DataType::Binary => arr.as_any().downcast_ref::<BinaryArray>().unwrap().value(idx),
        DataType::LargeBinary => arr.as_any().downcast_ref::<LargeBinaryArray>().unwrap().value(idx),
        DataType::FixedSizeBinary(_) => arr
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .unwrap()
            .value(idx),
        _ => return -2,
    };
    if !out.is_null() && out_cap >= bytes.len() as c_int {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len());
    }
    bytes.len() as c_int
}

#[no_mangle]
pub unsafe extern "C" fn ar_free_array(p: *mut ArrayHandle) {
    drop_box(p);
}

// Return a binary cell's contents as a lowercase hex string. Avoids the
// caller-allocated out-buffer pattern (which is fragile across Chuks
// VM/AOT due to unaligned int reads); the Chuks side parses two hex
// chars per byte. Free with `ar_free_string`.
#[no_mangle]
pub unsafe extern "C" fn ar_array_get_bytes_hex(
    a: *const ArrayHandle,
    i: c_int,
) -> *mut c_char {
    if a.is_null() || i < 0 {
        return ptr::null_mut();
    }
    let arr = &(*a).inner;
    if (i as usize) >= arr.len() {
        return ptr::null_mut();
    }
    let idx = i as usize;
    let bytes: &[u8] = match arr.data_type() {
        DataType::Binary => arr.as_any().downcast_ref::<BinaryArray>().unwrap().value(idx),
        DataType::LargeBinary => arr.as_any().downcast_ref::<LargeBinaryArray>().unwrap().value(idx),
        DataType::FixedSizeBinary(_) => arr
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .unwrap()
            .value(idx),
        _ => return ptr::null_mut(),
    };
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        // Lowercase hex, two chars per byte.
        s.push_str(&format!("{:02x}", b));
    }
    ret_cstr(s)
}

// ── RecordBatch ─────────────────────────────────────────────────────

pub struct BatchHandle {
    inner: RecordBatch,
}

// Builder pattern, same rationale as SchemaBuilder.
pub struct BatchBuilderHandle {
    schema: Arc<Schema>,
    arrays: Vec<ArrayRef>,
}

#[no_mangle]
pub unsafe extern "C" fn ar_batch_builder_new(
    schema: *const SchemaHandle,
) -> *mut BatchBuilderHandle {
    if schema.is_null() {
        return ptr::null_mut();
    }
    box_into_raw(BatchBuilderHandle {
        schema: (*schema).inner.clone(),
        arrays: Vec::new(),
    })
}

#[no_mangle]
pub unsafe extern "C" fn ar_batch_builder_add_array(
    bb: *mut BatchBuilderHandle,
    a: *const ArrayHandle,
) -> c_int {
    if bb.is_null() || a.is_null() {
        return -1;
    }
    (*bb).arrays.push((*a).inner.clone());
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_batch_builder_finish(
    bb: *mut BatchBuilderHandle,
) -> *mut BatchHandle {
    if bb.is_null() {
        return ptr::null_mut();
    }
    let owned: Box<BatchBuilderHandle> = Box::from_raw(bb);
    if owned.schema.fields().len() != owned.arrays.len() {
        return ptr::null_mut();
    }
    match RecordBatch::try_new(owned.schema, owned.arrays) {
        Ok(b) => box_into_raw(BatchHandle { inner: b }),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_free_batch_builder(p: *mut BatchBuilderHandle) {
    drop_box(p);
}

#[no_mangle]
pub unsafe extern "C" fn ar_batch_num_rows(b: *const BatchHandle) -> c_int {
    if b.is_null() {
        return 0;
    }
    (*b).inner.num_rows() as c_int
}

#[no_mangle]
pub unsafe extern "C" fn ar_batch_num_columns(b: *const BatchHandle) -> c_int {
    if b.is_null() {
        return 0;
    }
    (*b).inner.num_columns() as c_int
}

#[no_mangle]
pub unsafe extern "C" fn ar_batch_schema(b: *const BatchHandle) -> *mut SchemaHandle {
    if b.is_null() {
        return ptr::null_mut();
    }
    box_into_raw(SchemaHandle {
        inner: (*b).inner.schema(),
    })
}

#[no_mangle]
pub unsafe extern "C" fn ar_batch_column(b: *const BatchHandle, i: c_int) -> *mut ArrayHandle {
    if b.is_null() || i < 0 {
        return ptr::null_mut();
    }
    let rb = &(*b).inner;
    if (i as usize) >= rb.num_columns() {
        return ptr::null_mut();
    }
    box_into_raw(ArrayHandle {
        inner: rb.column(i as usize).clone(),
    })
}

#[no_mangle]
pub unsafe extern "C" fn ar_free_batch(p: *mut BatchHandle) {
    drop_box(p);
}

// ── Table (Schema + chunked arrays = ordered list of RecordBatches) ─

pub struct TableHandle {
    schema: Arc<Schema>,
    batches: Vec<RecordBatch>,
}

pub struct TableBuilderHandle {
    schema: Arc<Schema>,
    batches: Vec<RecordBatch>,
}

#[no_mangle]
pub unsafe extern "C" fn ar_table_builder_new(
    schema: *const SchemaHandle,
) -> *mut TableBuilderHandle {
    if schema.is_null() {
        return ptr::null_mut();
    }
    box_into_raw(TableBuilderHandle {
        schema: (*schema).inner.clone(),
        batches: Vec::new(),
    })
}

#[no_mangle]
pub unsafe extern "C" fn ar_table_builder_add_batch(
    tb: *mut TableBuilderHandle,
    b: *const BatchHandle,
) -> c_int {
    if tb.is_null() || b.is_null() {
        return -1;
    }
    let rb: RecordBatch = (*b).inner.clone();
    if rb.schema().fields() != (*tb).schema.fields() {
        return -2;
    }
    (*tb).batches.push(rb);
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_table_builder_finish(
    tb: *mut TableBuilderHandle,
) -> *mut TableHandle {
    if tb.is_null() {
        return ptr::null_mut();
    }
    let owned: Box<TableBuilderHandle> = Box::from_raw(tb);
    box_into_raw(TableHandle {
        schema: owned.schema,
        batches: owned.batches,
    })
}

#[no_mangle]
pub unsafe extern "C" fn ar_free_table_builder(p: *mut TableBuilderHandle) {
    drop_box(p);
}

#[no_mangle]
pub unsafe extern "C" fn ar_table_num_rows(t: *const TableHandle) -> c_int {
    if t.is_null() {
        return 0;
    }
    (*t).batches.iter().map(|b| b.num_rows()).sum::<usize>() as c_int
}

#[no_mangle]
pub unsafe extern "C" fn ar_table_num_columns(t: *const TableHandle) -> c_int {
    if t.is_null() {
        return 0;
    }
    (*t).schema.fields().len() as c_int
}

#[no_mangle]
pub unsafe extern "C" fn ar_table_num_batches(t: *const TableHandle) -> c_int {
    if t.is_null() {
        return 0;
    }
    (*t).batches.len() as c_int
}

#[no_mangle]
pub unsafe extern "C" fn ar_table_schema(t: *const TableHandle) -> *mut SchemaHandle {
    if t.is_null() {
        return ptr::null_mut();
    }
    box_into_raw(SchemaHandle {
        inner: (*t).schema.clone(),
    })
}

#[no_mangle]
pub unsafe extern "C" fn ar_table_batch(t: *const TableHandle, i: c_int) -> *mut BatchHandle {
    if t.is_null() || i < 0 {
        return ptr::null_mut();
    }
    let batches_ref: &Vec<RecordBatch> = &(*t).batches;
    if (i as usize) >= batches_ref.len() {
        return ptr::null_mut();
    }
    box_into_raw(BatchHandle {
        inner: batches_ref[i as usize].clone(),
    })
}

#[no_mangle]
pub unsafe extern "C" fn ar_free_table(p: *mut TableHandle) {
    drop_box(p);
}

// ── CDI export (producer side) ─────────────────────────────────────
//
// Caller passes pointers to caller-allocated ArrowSchema (72 bytes) and
// ArrowArray (80 bytes) structs. The shim fills them in-place using
// `arrow::ffi::to_ffi`, which sets up release callbacks that drop the
// underlying Rust data when invoked. After ar_array_export, the Chuks-side
// ArrowArray/ArrowSchema is the sole owner of the exported data.

#[no_mangle]
pub unsafe extern "C" fn ar_array_export(
    a: *const ArrayHandle,
    out_schema: *mut FFI_ArrowSchema,
    out_array: *mut FFI_ArrowArray,
) -> c_int {
    if a.is_null() || out_schema.is_null() || out_array.is_null() {
        return -1;
    }
    let data = (*a).inner.to_data();
    match to_ffi(&data) {
        Ok((ffi_arr, ffi_sch)) => {
            // Write through pointers (move semantics).
            std::ptr::write(out_schema, ffi_sch);
            std::ptr::write(out_array, ffi_arr);
            0
        }
        Err(_) => -2,
    }
}

// ── CDI import (consumer side) ─────────────────────────────────────
//
// Wrap a foreign-produced ArrowSchema + ArrowArray (typically from
// std/chuksArrow) as a Chuks ArrayHandle. The wrapped data takes ownership
// of the foreign-side release callbacks (they will be invoked when the
// returned ArrayHandle is freed).

#[no_mangle]
pub unsafe extern "C" fn ar_array_import(
    schema: *mut FFI_ArrowSchema,
    array: *mut FFI_ArrowArray,
) -> *mut ArrayHandle {
    if schema.is_null() || array.is_null() {
        return ptr::null_mut();
    }
    // Move the structs out of the caller's memory (CDI semantics).
    let ffi_sch = std::ptr::read(schema);
    let ffi_arr = std::ptr::read(array);
    // Zero the original memory so the caller's release path is a no-op
    // (release pointer is now NULL).
    std::ptr::write_bytes(schema as *mut u8, 0, std::mem::size_of::<FFI_ArrowSchema>());
    std::ptr::write_bytes(array as *mut u8, 0, std::mem::size_of::<FFI_ArrowArray>());

    match from_ffi(ffi_arr, &ffi_sch) {
        Ok(data) => {
            let arr: ArrayRef = arrow::array::make_array(data);
            box_into_raw(ArrayHandle { inner: arr })
        }
        Err(_) => ptr::null_mut(),
    }
}

// ── FixedSizeBinary / Binary bytes from i64-stride buffer ──────────
//
// Chuks doesn't have a low-level byte-buffer write API, but it has a
// fast int64-slice write (one Go-side memcpy). To pass arbitrary bytes
// across the FFI, the Chuks side packs each byte into the low octet of
// an i64 entry. The shim reads `n` i64's and emits a contiguous byte
// vector of length `n` as one Binary / LargeBinary / FixedSizeBinary
// value.

#[no_mangle]
pub unsafe extern "C" fn ar_builder_append_bytes_from_i64(
    h: *mut BuilderHandle,
    data: *const i64,
    n: c_int,
) -> c_int {
    if h.is_null() || data.is_null() || n < 0 {
        return -1;
    }
    let n = n as usize;
    let dt = (*h).dtype.clone();
    let src = std::slice::from_raw_parts(data, n);
    let bytes: Vec<u8> = src.iter().map(|v| *v as u8).collect();
    let b = &mut (*h).inner;
    match dt {
        DataType::Binary => b
            .as_any_mut()
            .downcast_mut::<BinaryBuilder>()
            .unwrap()
            .append_value(&bytes),
        DataType::LargeBinary => b
            .as_any_mut()
            .downcast_mut::<LargeBinaryBuilder>()
            .unwrap()
            .append_value(&bytes),
        DataType::FixedSizeBinary(w) => {
            if (w as usize) != n {
                return -3;
            }
            let fb = b
                .as_any_mut()
                .downcast_mut::<FixedSizeBinaryBuilder>()
                .unwrap();
            if fb.append_value(&bytes).is_err() {
                return -4;
            }
        }
        _ => return -2,
    }
    0
}

// Append a single Binary / LargeBinary / FixedSizeBinary value from a
// lowercase hex string (two chars per byte). Used as a fallback transport
// because the AOT-compiled Chuks `writeInt64Slice` builtin does not
// reliably pack typed `[]int` slices into a contiguous int64 buffer.
#[no_mangle]
pub unsafe extern "C" fn ar_builder_append_bytes_hex(
    h: *mut BuilderHandle,
    hex: *const c_char,
) -> c_int {
    if h.is_null() {
        return -1;
    }
    let s = match cstr_to_str(hex) {
        Some(v) => v,
        None => return -1,
    };
    if s.len() % 2 != 0 {
        return -5;
    }
    let n = s.len() / 2;
    let mut bytes: Vec<u8> = Vec::with_capacity(n);
    let chars: Vec<u8> = s.as_bytes().to_vec();
    let nibble = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut i = 0;
    while i < chars.len() {
        let hi = match nibble(chars[i]) { Some(v) => v, None => return -5 };
        let lo = match nibble(chars[i + 1]) { Some(v) => v, None => return -5 };
        bytes.push((hi << 4) | lo);
        i += 2;
    }
    let dt = (*h).dtype.clone();
    let b = &mut (*h).inner;
    match dt {
        DataType::Binary => b
            .as_any_mut()
            .downcast_mut::<BinaryBuilder>()
            .unwrap()
            .append_value(&bytes),
        DataType::LargeBinary => b
            .as_any_mut()
            .downcast_mut::<LargeBinaryBuilder>()
            .unwrap()
            .append_value(&bytes),
        DataType::FixedSizeBinary(w) => {
            if (w as usize) != n {
                return -3;
            }
            let fb = b
                .as_any_mut()
                .downcast_mut::<FixedSizeBinaryBuilder>()
                .unwrap();
            if fb.append_value(&bytes).is_err() {
                return -4;
            }
        }
        _ => return -2,
    }
    0
}

// ── Decimal128 ─────────────────────────────────────────────────────

// Parse a decimal string like "123.45" into the unscaled i128 the builder
// expects, given target scale. Returns None on parse error or overflow.
fn parse_decimal_i128(s: &str, scale: i8) -> Option<i128> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest)
    } else {
        (false, s)
    };
    let (int_part, frac_part) = match body.find('.') {
        Some(i) => (&body[..i], &body[i + 1..]),
        None => (body, ""),
    };
    if !int_part.chars().all(|c| c.is_ascii_digit()) && !int_part.is_empty() {
        return None;
    }
    if !frac_part.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    // Build the i128 value scaled to `scale` decimal digits.
    let mut digits: String = int_part.to_string();
    digits.push_str(frac_part);
    let scale_us = scale as i32;
    let frac_len = frac_part.len() as i32;
    if scale_us >= frac_len {
        // Pad with zeros to reach the target scale.
        for _ in 0..(scale_us - frac_len) {
            digits.push('0');
        }
    } else {
        // Truncate (caller wanted less scale than provided fraction).
        let new_len = (digits.len() as i32 - (frac_len - scale_us)) as usize;
        digits.truncate(new_len);
    }
    if digits.is_empty() {
        return Some(0);
    }
    let v = digits.parse::<i128>().ok()?;
    Some(if neg { -v } else { v })
}

// Decimal256 parser — same logic as i128 but emits an `i256`.
fn parse_decimal_i256(s: &str, scale: i8) -> Option<i256> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest)
    } else {
        (false, s)
    };
    let (int_part, frac_part) = match body.find('.') {
        Some(i) => (&body[..i], &body[i + 1..]),
        None => (body, ""),
    };
    if !int_part.chars().all(|c| c.is_ascii_digit()) && !int_part.is_empty() {
        return None;
    }
    if !frac_part.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let mut digits: String = int_part.to_string();
    digits.push_str(frac_part);
    let scale_us = scale as i32;
    let frac_len = frac_part.len() as i32;
    if scale_us >= frac_len {
        for _ in 0..(scale_us - frac_len) {
            digits.push('0');
        }
    } else {
        let new_len = (digits.len() as i32 - (frac_len - scale_us)) as usize;
        digits.truncate(new_len);
    }
    if digits.is_empty() {
        return Some(i256::from_i128(0));
    }
    // i256 has from_string for decimal parsing.
    let v = i256::from_string(&digits)?;
    if neg {
        v.checked_neg()
    } else {
        Some(v)
    }
}

// Format an unscaled i128 back to a decimal string with the given scale.
fn format_decimal_i128(v: i128, scale: i8) -> String {
    if scale <= 0 {
        return v.to_string();
    }
    let neg = v < 0;
    let abs_s = (if neg { -v } else { v }).to_string();
    let sc = scale as usize;
    let (int_part, frac_part) = if abs_s.len() <= sc {
        let pad = sc - abs_s.len();
        let mut frac = "0".repeat(pad);
        frac.push_str(&abs_s);
        ("0".to_string(), frac)
    } else {
        let split = abs_s.len() - sc;
        (abs_s[..split].to_string(), abs_s[split..].to_string())
    };
    let body = if frac_part.is_empty() {
        int_part
    } else {
        format!("{}.{}", int_part, frac_part)
    };
    if neg { format!("-{}", body) } else { body }
}

fn format_decimal_i256(v: i256, scale: i8) -> String {
    // i256's Display prints the unscaled signed integer.
    let s = v.to_string();
    if scale <= 0 {
        return s;
    }
    let neg = s.starts_with('-');
    let abs_s: &str = if neg { &s[1..] } else { &s };
    let sc = scale as usize;
    let (int_part, frac_part) = if abs_s.len() <= sc {
        let pad = sc - abs_s.len();
        let mut frac = "0".repeat(pad);
        frac.push_str(abs_s);
        ("0".to_string(), frac)
    } else {
        let split = abs_s.len() - sc;
        (abs_s[..split].to_string(), abs_s[split..].to_string())
    };
    let body = if frac_part.is_empty() {
        int_part
    } else {
        format!("{}.{}", int_part, frac_part)
    };
    if neg { format!("-{}", body) } else { body }
}

#[no_mangle]
pub unsafe extern "C" fn ar_builder_append_decimal(
    h: *mut BuilderHandle,
    s: *const c_char,
) -> c_int {
    if h.is_null() {
        return -1;
    }
    let v = match cstr_to_str(s) {
        Some(v) => v,
        None => return -3,
    };
    let dt = (*h).dtype.clone();
    let b = &mut (*h).inner;
    match dt {
        DataType::Decimal128(_, scale) => {
            let parsed = match parse_decimal_i128(v, scale) {
                Some(n) => n,
                None => return -3,
            };
            let db = b.as_any_mut().downcast_mut::<Decimal128Builder>().unwrap();
            db.append_value(parsed);
        }
        DataType::Decimal256(_, scale) => {
            let parsed = match parse_decimal_i256(v, scale) {
                Some(n) => n,
                None => return -3,
            };
            let db = b.as_any_mut().downcast_mut::<Decimal256Builder>().unwrap();
            db.append_value(parsed);
        }
        _ => return -2,
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_get_decimal(
    a: *const ArrayHandle,
    i: c_int,
) -> *mut c_char {
    if a.is_null() || i < 0 {
        return ptr::null_mut();
    }
    let arr = &(*a).inner;
    if (i as usize) >= arr.len() {
        return ptr::null_mut();
    }
    let idx = i as usize;
    let s: String = match arr.data_type() {
        DataType::Decimal128(_, scale) => {
            let da = arr.as_any().downcast_ref::<Decimal128Array>().unwrap();
            format_decimal_i128(da.value(idx), *scale)
        }
        DataType::Decimal256(_, scale) => {
            let da = arr.as_any().downcast_ref::<Decimal256Array>().unwrap();
            format_decimal_i256(da.value(idx), *scale)
        }
        _ => return ptr::null_mut(),
    };
    ret_cstr(s)
}

// ── IPC / Feather (Arrow File format) ──────────────────────────────
//
// The Arrow IPC File format (a.k.a. Feather V2) is the canonical on-disk
// format for Arrow tables. We serialize a Table (= schema + chunks) to a
// single file and read it back. Compression (LZ4 / ZSTD) is supported via
// `ar_table_write_ipc_compressed`. The reader auto-detects compression.

#[no_mangle]
pub unsafe extern "C" fn ar_table_write_ipc(
    t: *const TableHandle,
    path: *const c_char,
) -> c_int {
    ar_table_write_ipc_compressed(t, path, ptr::null())
}

// codec is one of: NULL / "" / "none" → uncompressed
//                  "lz4" → LZ4_FRAME
//                  "zstd" → ZSTD
// Anything else returns -6.
#[no_mangle]
pub unsafe extern "C" fn ar_table_write_ipc_compressed(
    t: *const TableHandle,
    path: *const c_char,
    codec: *const c_char,
) -> c_int {
    if t.is_null() {
        return -1;
    }
    let p = match cstr_to_str(path) {
        Some(s) => s,
        None => return -1,
    };

    // Resolve compression.
    let codec_str = if codec.is_null() {
        ""
    } else {
        match cstr_to_str(codec) {
            Some(s) => s,
            None => "",
        }
    };
    let compression: Option<arrow::ipc::CompressionType> = match codec_str {
        "" | "none" => None,
        "lz4" | "lz4_frame" | "LZ4_FRAME" => Some(arrow::ipc::CompressionType::LZ4_FRAME),
        "zstd" | "ZSTD" => Some(arrow::ipc::CompressionType::ZSTD),
        _ => return -6,
    };

    let file = match File::create(p) {
        Ok(f) => f,
        Err(_) => return -2,
    };
    let buf = BufWriter::new(file);
    let schema = (*t).schema.as_ref().clone();

    let write_opts = match arrow::ipc::writer::IpcWriteOptions::try_new(
        8,
        false,
        arrow::ipc::MetadataVersion::V5,
    ) {
        Ok(o) => match compression {
            Some(c) => match o.try_with_compression(Some(c)) {
                Ok(o2) => o2,
                Err(_) => return -3,
            },
            None => o,
        },
        Err(_) => return -3,
    };
    let mut writer = match FileWriter::try_new_with_options(buf, &schema, write_opts) {
        Ok(w) => w,
        Err(_) => return -3,
    };
    for batch in (*t).batches.iter() {
        if writer.write(batch).is_err() {
            return -4;
        }
    }
    if writer.finish().is_err() {
        return -5;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_table_read_ipc(path: *const c_char) -> *mut TableHandle {
    let p = match cstr_to_str(path) {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let file = match File::open(p) {
        Ok(f) => f,
        Err(_) => return ptr::null_mut(),
    };
    let reader = match FileReader::try_new(file, None) {
        Ok(r) => r,
        Err(_) => return ptr::null_mut(),
    };
    let schema = reader.schema();
    let mut batches: Vec<RecordBatch> = Vec::new();
    for b in reader {
        match b {
            Ok(rb) => batches.push(rb),
            Err(_) => return ptr::null_mut(),
        }
    }
    box_into_raw(TableHandle { schema, batches })
}

// ── Compute kernels (Phase A3) ─────────────────────────────────────
//
// Wraps the `arrow::compute` family plus a small set of hand-rolled
// helpers (string ops, group-by, hash-join) where arrow-rs does not
// ship a ready-made kernel.
//
// All kernels return a fresh handle on success and NULL on failure.
// Caller frees with the matching `ar_free_array` / `ar_free_batch`.

use arrow::array::Datum;
use arrow::compute::SortOptions;

#[no_mangle]
pub unsafe extern "C" fn ar_compute_filter(
    a: *const ArrayHandle,
    mask: *const ArrayHandle,
) -> *mut ArrayHandle {
    if a.is_null() || mask.is_null() {
        return ptr::null_mut();
    }
    let m = match (*mask).inner.as_any().downcast_ref::<BooleanArray>() {
        Some(m) => m,
        None => return ptr::null_mut(),
    };
    match arrow::compute::filter((*a).inner.as_ref(), m) {
        Ok(out) => box_into_raw(ArrayHandle { inner: out }),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_filter_batch(
    b: *const BatchHandle,
    mask: *const ArrayHandle,
) -> *mut BatchHandle {
    if b.is_null() || mask.is_null() {
        return ptr::null_mut();
    }
    let m = match (*mask).inner.as_any().downcast_ref::<BooleanArray>() {
        Some(m) => m,
        None => return ptr::null_mut(),
    };
    match arrow::compute::filter_record_batch(&(*b).inner, m) {
        Ok(out) => box_into_raw(BatchHandle { inner: out }),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_take(
    a: *const ArrayHandle,
    indices: *const ArrayHandle,
) -> *mut ArrayHandle {
    if a.is_null() || indices.is_null() {
        return ptr::null_mut();
    }
    match arrow::compute::take((*a).inner.as_ref(), (*indices).inner.as_ref(), None) {
        Ok(out) => box_into_raw(ArrayHandle { inner: out }),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_take_batch(
    b: *const BatchHandle,
    indices: *const ArrayHandle,
) -> *mut BatchHandle {
    if b.is_null() || indices.is_null() {
        return ptr::null_mut();
    }
    let rb = &(*b).inner;
    let idx = (*indices).inner.as_ref();
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(rb.num_columns());
    for c in rb.columns() {
        match arrow::compute::take(c.as_ref(), idx, None) {
            Ok(out) => cols.push(out),
            Err(_) => return ptr::null_mut(),
        }
    }
    match RecordBatch::try_new(rb.schema(), cols) {
        Ok(out) => box_into_raw(BatchHandle { inner: out }),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_cast(
    a: *const ArrayHandle,
    type_code: *const c_char,
) -> *mut ArrayHandle {
    if a.is_null() {
        return ptr::null_mut();
    }
    let tc = match cstr_to_str(type_code) {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let dt = match parse_dtype(tc) {
        Some(d) => d,
        None => return ptr::null_mut(),
    };
    match arrow::compute::cast((*a).inner.as_ref(), &dt) {
        Ok(out) => box_into_raw(ArrayHandle { inner: out }),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_sort(
    a: *const ArrayHandle,
    descending: c_int,
    nulls_first: c_int,
) -> *mut ArrayHandle {
    if a.is_null() {
        return ptr::null_mut();
    }
    let opts = SortOptions {
        descending: descending != 0,
        nulls_first: nulls_first != 0,
    };
    match arrow::compute::sort((*a).inner.as_ref(), Some(opts)) {
        Ok(out) => box_into_raw(ArrayHandle { inner: out }),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_sort_indices(
    a: *const ArrayHandle,
    descending: c_int,
    nulls_first: c_int,
) -> *mut ArrayHandle {
    if a.is_null() {
        return ptr::null_mut();
    }
    let opts = SortOptions {
        descending: descending != 0,
        nulls_first: nulls_first != 0,
    };
    match arrow::compute::sort_to_indices((*a).inner.as_ref(), Some(opts), None) {
        Ok(idx) => {
            let arr: ArrayRef = Arc::new(idx);
            box_into_raw(ArrayHandle { inner: arr })
        }
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_sort_batch(
    b: *const BatchHandle,
    col_idx: c_int,
    descending: c_int,
    nulls_first: c_int,
) -> *mut BatchHandle {
    if b.is_null() {
        return ptr::null_mut();
    }
    let rb = &(*b).inner;
    if col_idx < 0 || (col_idx as usize) >= rb.num_columns() {
        return ptr::null_mut();
    }
    let opts = SortOptions {
        descending: descending != 0,
        nulls_first: nulls_first != 0,
    };
    let key = rb.column(col_idx as usize);
    let idx = match arrow::compute::sort_to_indices(key.as_ref(), Some(opts), None) {
        Ok(i) => i,
        Err(_) => return ptr::null_mut(),
    };
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(rb.num_columns());
    for c in rb.columns() {
        match arrow::compute::take(c.as_ref(), &idx, None) {
            Ok(out) => cols.push(out),
            Err(_) => return ptr::null_mut(),
        }
    }
    match RecordBatch::try_new(rb.schema(), cols) {
        Ok(out) => box_into_raw(BatchHandle { inner: out }),
        Err(_) => ptr::null_mut(),
    }
}

// ── Comparison kernels ─────────────────────────────────────────────

unsafe fn cmp_dispatch<F>(
    a: *const ArrayHandle,
    b: *const ArrayHandle,
    op: F,
) -> *mut ArrayHandle
where
    F: Fn(&dyn Datum, &dyn Datum) -> Result<BooleanArray, arrow::error::ArrowError>,
{
    if a.is_null() || b.is_null() {
        return ptr::null_mut();
    }
    let l = &(*a).inner;
    let r = &(*b).inner;
    match op(l, r) {
        Ok(out) => {
            let arr: ArrayRef = Arc::new(out);
            box_into_raw(ArrayHandle { inner: arr })
        }
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_eq(a: *const ArrayHandle, b: *const ArrayHandle) -> *mut ArrayHandle {
    cmp_dispatch(a, b, arrow::compute::kernels::cmp::eq)
}
#[no_mangle]
pub unsafe extern "C" fn ar_compute_neq(a: *const ArrayHandle, b: *const ArrayHandle) -> *mut ArrayHandle {
    cmp_dispatch(a, b, arrow::compute::kernels::cmp::neq)
}
#[no_mangle]
pub unsafe extern "C" fn ar_compute_lt(a: *const ArrayHandle, b: *const ArrayHandle) -> *mut ArrayHandle {
    cmp_dispatch(a, b, arrow::compute::kernels::cmp::lt)
}
#[no_mangle]
pub unsafe extern "C" fn ar_compute_lte(a: *const ArrayHandle, b: *const ArrayHandle) -> *mut ArrayHandle {
    cmp_dispatch(a, b, arrow::compute::kernels::cmp::lt_eq)
}
#[no_mangle]
pub unsafe extern "C" fn ar_compute_gt(a: *const ArrayHandle, b: *const ArrayHandle) -> *mut ArrayHandle {
    cmp_dispatch(a, b, arrow::compute::kernels::cmp::gt)
}
#[no_mangle]
pub unsafe extern "C" fn ar_compute_gte(a: *const ArrayHandle, b: *const ArrayHandle) -> *mut ArrayHandle {
    cmp_dispatch(a, b, arrow::compute::kernels::cmp::gt_eq)
}

// ── Arithmetic kernels ─────────────────────────────────────────────

unsafe fn num_dispatch<F>(
    a: *const ArrayHandle,
    b: *const ArrayHandle,
    op: F,
) -> *mut ArrayHandle
where
    F: Fn(&dyn Datum, &dyn Datum) -> Result<ArrayRef, arrow::error::ArrowError>,
{
    if a.is_null() || b.is_null() {
        return ptr::null_mut();
    }
    let l = &(*a).inner;
    let r = &(*b).inner;
    match op(l, r) {
        Ok(out) => box_into_raw(ArrayHandle { inner: out }),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_add(a: *const ArrayHandle, b: *const ArrayHandle) -> *mut ArrayHandle {
    num_dispatch(a, b, arrow::compute::kernels::numeric::add)
}
#[no_mangle]
pub unsafe extern "C" fn ar_compute_sub(a: *const ArrayHandle, b: *const ArrayHandle) -> *mut ArrayHandle {
    num_dispatch(a, b, arrow::compute::kernels::numeric::sub)
}
#[no_mangle]
pub unsafe extern "C" fn ar_compute_mul(a: *const ArrayHandle, b: *const ArrayHandle) -> *mut ArrayHandle {
    num_dispatch(a, b, arrow::compute::kernels::numeric::mul)
}
#[no_mangle]
pub unsafe extern "C" fn ar_compute_div(a: *const ArrayHandle, b: *const ArrayHandle) -> *mut ArrayHandle {
    num_dispatch(a, b, arrow::compute::kernels::numeric::div)
}

// ── Boolean combinators ────────────────────────────────────────────

#[no_mangle]
pub unsafe extern "C" fn ar_compute_and(
    a: *const ArrayHandle,
    b: *const ArrayHandle,
) -> *mut ArrayHandle {
    if a.is_null() || b.is_null() {
        return ptr::null_mut();
    }
    let la = (*a).inner.as_any().downcast_ref::<BooleanArray>();
    let lb = (*b).inner.as_any().downcast_ref::<BooleanArray>();
    let (la, lb) = match (la, lb) {
        (Some(la), Some(lb)) => (la, lb),
        _ => return ptr::null_mut(),
    };
    match arrow::compute::kernels::boolean::and(la, lb) {
        Ok(out) => {
            let arr: ArrayRef = Arc::new(out);
            box_into_raw(ArrayHandle { inner: arr })
        }
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_or(
    a: *const ArrayHandle,
    b: *const ArrayHandle,
) -> *mut ArrayHandle {
    if a.is_null() || b.is_null() {
        return ptr::null_mut();
    }
    let la = (*a).inner.as_any().downcast_ref::<BooleanArray>();
    let lb = (*b).inner.as_any().downcast_ref::<BooleanArray>();
    let (la, lb) = match (la, lb) {
        (Some(la), Some(lb)) => (la, lb),
        _ => return ptr::null_mut(),
    };
    match arrow::compute::kernels::boolean::or(la, lb) {
        Ok(out) => {
            let arr: ArrayRef = Arc::new(out);
            box_into_raw(ArrayHandle { inner: arr })
        }
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_not(a: *const ArrayHandle) -> *mut ArrayHandle {
    if a.is_null() {
        return ptr::null_mut();
    }
    let la = match (*a).inner.as_any().downcast_ref::<BooleanArray>() {
        Some(la) => la,
        None => return ptr::null_mut(),
    };
    match arrow::compute::kernels::boolean::not(la) {
        Ok(out) => {
            let arr: ArrayRef = Arc::new(out);
            box_into_raw(ArrayHandle { inner: arr })
        }
        Err(_) => ptr::null_mut(),
    }
}

// ── String kernels (UTF8) ──────────────────────────────────────────

fn as_utf8(a: &ArrayRef) -> Option<&StringArray> {
    a.as_any().downcast_ref::<StringArray>()
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_str_length(a: *const ArrayHandle) -> *mut ArrayHandle {
    if a.is_null() {
        return ptr::null_mut();
    }
    let s = match as_utf8(&(*a).inner) {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let mut b = Int32Builder::with_capacity(s.len());
    for i in 0..s.len() {
        if s.is_null(i) {
            b.append_null();
        } else {
            b.append_value(s.value(i).chars().count() as i32);
        }
    }
    let arr: ArrayRef = Arc::new(b.finish());
    box_into_raw(ArrayHandle { inner: arr })
}

unsafe fn str_predicate<F: Fn(&str) -> bool>(
    a: *const ArrayHandle,
    pred: F,
) -> *mut ArrayHandle {
    if a.is_null() {
        return ptr::null_mut();
    }
    let s = match as_utf8(&(*a).inner) {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let mut b = BooleanBuilder::with_capacity(s.len());
    for i in 0..s.len() {
        if s.is_null(i) {
            b.append_null();
        } else {
            b.append_value(pred(s.value(i)));
        }
    }
    let arr: ArrayRef = Arc::new(b.finish());
    box_into_raw(ArrayHandle { inner: arr })
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_str_contains(
    a: *const ArrayHandle,
    needle: *const c_char,
) -> *mut ArrayHandle {
    let n = match cstr_to_str(needle) {
        Some(s) => s.to_string(),
        None => return ptr::null_mut(),
    };
    str_predicate(a, |v| v.contains(&n))
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_str_starts_with(
    a: *const ArrayHandle,
    prefix: *const c_char,
) -> *mut ArrayHandle {
    let p = match cstr_to_str(prefix) {
        Some(s) => s.to_string(),
        None => return ptr::null_mut(),
    };
    str_predicate(a, |v| v.starts_with(&p))
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_str_ends_with(
    a: *const ArrayHandle,
    suffix: *const c_char,
) -> *mut ArrayHandle {
    let p = match cstr_to_str(suffix) {
        Some(s) => s.to_string(),
        None => return ptr::null_mut(),
    };
    str_predicate(a, |v| v.ends_with(&p))
}

unsafe fn str_map<F: Fn(&str) -> String>(
    a: *const ArrayHandle,
    f: F,
) -> *mut ArrayHandle {
    if a.is_null() {
        return ptr::null_mut();
    }
    let s = match as_utf8(&(*a).inner) {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let mut b = StringBuilder::with_capacity(s.len(), s.len() * 8);
    for i in 0..s.len() {
        if s.is_null(i) {
            b.append_null();
        } else {
            b.append_value(f(s.value(i)));
        }
    }
    let arr: ArrayRef = Arc::new(b.finish());
    box_into_raw(ArrayHandle { inner: arr })
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_str_lower(a: *const ArrayHandle) -> *mut ArrayHandle {
    str_map(a, |v| v.to_lowercase())
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_str_upper(a: *const ArrayHandle) -> *mut ArrayHandle {
    str_map(a, |v| v.to_uppercase())
}

// ── Aggregates ─────────────────────────────────────────────────────
//
// Return a JSON-encoded scalar so the chuks side can decode uniformly:
//   integer    → "42"
//   float      → "3.14"
//   string     → "\"foo\""
//   null/empty → "null"

fn agg_json_int(v: Option<i64>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "null".to_string(),
    }
}

fn agg_json_float(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_nan() => "null".to_string(),
        Some(x) => format!("{}", x),
        None => "null".to_string(),
    }
}

fn agg_json_string(v: Option<&str>) -> String {
    match v {
        Some(s) => {
            // JSON-escape minimal (no control chars in our tests)
            let escaped = s.replace('\\', "\\\\").replace('"', "\\\"");
            format!("\"{}\"", escaped)
        }
        None => "null".to_string(),
    }
}

unsafe fn agg_op(arr: &ArrayRef, op: u8) -> String {
    use arrow::array::*;
    macro_rules! reduce_num {
        ($a:expr, $ty:ty, $is_float:expr) => {{
            let a = $a;
            if a.len() == 0 || a.null_count() == a.len() {
                return "null".to_string();
            }
            match op {
                0 => {
                    // sum
                    if $is_float {
                        let mut s = 0f64;
                        for i in 0..a.len() {
                            if !a.is_null(i) { s += a.value(i) as f64; }
                        }
                        return agg_json_float(Some(s));
                    } else {
                        let mut s: i64 = 0;
                        for i in 0..a.len() {
                            if !a.is_null(i) { s += a.value(i) as i64; }
                        }
                        return agg_json_int(Some(s));
                    }
                }
                1 => {
                    // min
                    let mut m: Option<f64> = None;
                    let mut mi: Option<i64> = None;
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            let v = a.value(i) as f64;
                            m = Some(m.map_or(v, |c| if v < c { v } else { c }));
                            let iv = a.value(i) as i64;
                            mi = Some(mi.map_or(iv, |c| if iv < c { iv } else { c }));
                        }
                    }
                    if $is_float { return agg_json_float(m); }
                    return agg_json_int(mi);
                }
                2 => {
                    // max
                    let mut m: Option<f64> = None;
                    let mut mi: Option<i64> = None;
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            let v = a.value(i) as f64;
                            m = Some(m.map_or(v, |c| if v > c { v } else { c }));
                            let iv = a.value(i) as i64;
                            mi = Some(mi.map_or(iv, |c| if iv > c { iv } else { c }));
                        }
                    }
                    if $is_float { return agg_json_float(m); }
                    return agg_json_int(mi);
                }
                3 => {
                    // mean
                    let mut s = 0f64;
                    let mut n = 0i64;
                    for i in 0..a.len() {
                        if !a.is_null(i) { s += a.value(i) as f64; n += 1; }
                    }
                    if n == 0 { return "null".to_string(); }
                    return agg_json_float(Some(s / n as f64));
                }
                4 => {
                    // count non-null
                    let n = (a.len() - a.null_count()) as i64;
                    return agg_json_int(Some(n));
                }
                _ => return "null".to_string(),
            }
        }};
    }

    let dt = arr.data_type().clone();
    match dt {
        DataType::Int8 => reduce_num!(arr.as_any().downcast_ref::<Int8Array>().unwrap(), Int8Array, false),
        DataType::Int16 => reduce_num!(arr.as_any().downcast_ref::<Int16Array>().unwrap(), Int16Array, false),
        DataType::Int32 => reduce_num!(arr.as_any().downcast_ref::<Int32Array>().unwrap(), Int32Array, false),
        DataType::Int64 => reduce_num!(arr.as_any().downcast_ref::<Int64Array>().unwrap(), Int64Array, false),
        DataType::UInt8 => reduce_num!(arr.as_any().downcast_ref::<UInt8Array>().unwrap(), UInt8Array, false),
        DataType::UInt16 => reduce_num!(arr.as_any().downcast_ref::<UInt16Array>().unwrap(), UInt16Array, false),
        DataType::UInt32 => reduce_num!(arr.as_any().downcast_ref::<UInt32Array>().unwrap(), UInt32Array, false),
        DataType::UInt64 => reduce_num!(arr.as_any().downcast_ref::<UInt64Array>().unwrap(), UInt64Array, false),
        DataType::Float32 => reduce_num!(arr.as_any().downcast_ref::<Float32Array>().unwrap(), Float32Array, true),
        DataType::Float64 => reduce_num!(arr.as_any().downcast_ref::<Float64Array>().unwrap(), Float64Array, true),
        DataType::Utf8 => {
            let a = arr.as_any().downcast_ref::<StringArray>().unwrap();
            if a.len() == 0 || a.null_count() == a.len() {
                return "null".to_string();
            }
            match op {
                1 => {
                    let mut m: Option<&str> = None;
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            let v = a.value(i);
                            m = Some(m.map_or(v, |c| if v < c { v } else { c }));
                        }
                    }
                    agg_json_string(m)
                }
                2 => {
                    let mut m: Option<&str> = None;
                    for i in 0..a.len() {
                        if !a.is_null(i) {
                            let v = a.value(i);
                            m = Some(m.map_or(v, |c| if v > c { v } else { c }));
                        }
                    }
                    agg_json_string(m)
                }
                4 => {
                    let n = (a.len() - a.null_count()) as i64;
                    agg_json_int(Some(n))
                }
                _ => "null".to_string(),
            }
        }
        DataType::Boolean => {
            let a = arr.as_any().downcast_ref::<BooleanArray>().unwrap();
            if op == 4 {
                let n = (a.len() - a.null_count()) as i64;
                return agg_json_int(Some(n));
            }
            "null".to_string()
        }
        _ => "null".to_string(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_agg(a: *const ArrayHandle, op: c_int) -> *mut c_char {
    if a.is_null() {
        return ret_cstr("null".to_string());
    }
    if op < 0 || op > 4 {
        return ret_cstr("null".to_string());
    }
    ret_cstr(agg_op(&(*a).inner, op as u8))
}

// ── Native scalar aggregates (A4.1, perf path) ─────────────────────
//
// Same semantics as `ar_compute_agg` but returns the result through a
// caller-allocated out-pointer + status flag, skipping the string
// stringify/parse round-trip. Use these from bindings whenever the
// numeric type is known.
//
// Status codes (return value):
//   0 = ok, value written through out
//   1 = null result (empty array or all-null)
//   2 = bad arg (null handle, unsupported op, unsupported type)

unsafe fn agg_f64_inner(arr: &ArrayRef, op: c_int, out: &mut f64) -> c_int {
    use arrow::compute::kernels::aggregate as agg;
    if arr.len() == 0 || arr.null_count() == arr.len() {
        return 1;
    }
    macro_rules! float_path {
        ($ArrTy:ty) => {{
            let a = arr.as_any().downcast_ref::<$ArrTy>().unwrap();
            match op {
                0 => agg::sum(a).map(|v| v as f64),
                1 => agg::min(a).map(|v| v as f64),
                2 => agg::max(a).map(|v| v as f64),
                3 => {
                    let s = agg::sum(a);
                    let n = (a.len() - a.null_count()) as f64;
                    s.map(|v| v as f64 / n)
                }
                _ => return 2,
            }
        }};
    }
    macro_rules! int_path {
        ($ArrTy:ty) => {{
            let a = arr.as_any().downcast_ref::<$ArrTy>().unwrap();
            match op {
                0 => agg::sum(a).map(|v| v as f64),
                1 => agg::min(a).map(|v| v as f64),
                2 => agg::max(a).map(|v| v as f64),
                3 => {
                    let s = agg::sum(a).map(|v| v as f64);
                    let n = (a.len() - a.null_count()) as f64;
                    s.map(|v| v / n)
                }
                _ => return 2,
            }
        }};
    }
    let result: Option<f64> = match arr.data_type() {
        DataType::Float32 => float_path!(Float32Array),
        DataType::Float64 => float_path!(Float64Array),
        DataType::Int8 => int_path!(Int8Array),
        DataType::Int16 => int_path!(Int16Array),
        DataType::Int32 => int_path!(Int32Array),
        DataType::Int64 => int_path!(Int64Array),
        DataType::UInt8 => int_path!(UInt8Array),
        DataType::UInt16 => int_path!(UInt16Array),
        DataType::UInt32 => int_path!(UInt32Array),
        DataType::UInt64 => int_path!(UInt64Array),
        _ => return 2,
    };
    match result {
        Some(v) => { *out = v; 0 }
        None => 1,
    }
}

unsafe fn agg_i64_inner(arr: &ArrayRef, op: c_int, out: &mut i64) -> c_int {
    use arrow::compute::kernels::aggregate as agg;
    if op == 4 {
        // count non-null — applies to any type.
        *out = (arr.len() - arr.null_count()) as i64;
        return 0;
    }
    if arr.len() == 0 || arr.null_count() == arr.len() {
        return 1;
    }
    macro_rules! int_path {
        ($ArrTy:ty) => {{
            let a = arr.as_any().downcast_ref::<$ArrTy>().unwrap();
            match op {
                0 => agg::sum(a).map(|v| v as i64),
                1 => agg::min(a).map(|v| v as i64),
                2 => agg::max(a).map(|v| v as i64),
                _ => return 2,
            }
        }};
    }
    let result: Option<i64> = match arr.data_type() {
        DataType::Int8 => int_path!(Int8Array),
        DataType::Int16 => int_path!(Int16Array),
        DataType::Int32 => int_path!(Int32Array),
        DataType::Int64 => int_path!(Int64Array),
        DataType::UInt8 => int_path!(UInt8Array),
        DataType::UInt16 => int_path!(UInt16Array),
        DataType::UInt32 => int_path!(UInt32Array),
        DataType::UInt64 => int_path!(UInt64Array),
        _ => return 2,
    };
    match result {
        Some(v) => { *out = v; 0 }
        None => 1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_agg_f64(
    a: *const ArrayHandle,
    op: c_int,
    out: *mut f64,
) -> c_int {
    if a.is_null() || out.is_null() {
        return 2;
    }
    agg_f64_inner(&(*a).inner, op, &mut *out)
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_agg_i64(
    a: *const ArrayHandle,
    op: c_int,
    out: *mut i64,
) -> c_int {
    if a.is_null() || out.is_null() {
        return 2;
    }
    agg_i64_inner(&(*a).inner, op, &mut *out)
}

// ── Group-by ───────────────────────────────────────────────────────
//
// Single key column (Int64 or Utf8) + single value column + agg op.
// Returns a 2-column RecordBatch: [key, agg_value]. Stable order
// (first-seen).

fn cmp_str(a: &str, b: &str) -> std::cmp::Ordering { a.cmp(b) }

// A4.1 fast group-by for Int64 key + (Int32/64 | Float32/64) value.
// Returns None if the column types don't match the supported set, which
// signals the caller to fall back to the generic path.
fn group_by_int64_fast(
    rb: &RecordBatch,
    kc: usize,
    vc: usize,
    op: u8,
    key_name: &str,
    val_name: &str,
) -> Option<RecordBatch> {
    let key = rb.column(kc);
    let val = rb.column(vc);
    let n = rb.num_rows();
    let k = key.as_any().downcast_ref::<Int64Array>()?;

    // First-seen ordering preserved by recording insertion index.
    let mut order: Vec<i64> = Vec::new();
    // For each key: (sum_f64, min_f64, max_f64, count_non_null)
    let mut acc: FastHashMap<i64, (f64, f64, f64, i64)> = FastHashMap::new();

    // Helper to upsert.
    fn upsert(
        acc: &mut FastHashMap<i64, (f64, f64, f64, i64)>,
        order: &mut Vec<i64>,
        key: i64,
        v_opt: Option<f64>,
    ) {
        let entry = acc.entry(key).or_insert_with(|| {
            order.push(key);
            (0.0, f64::INFINITY, f64::NEG_INFINITY, 0)
        });
        if let Some(v) = v_opt {
            entry.0 += v;
            if v < entry.1 { entry.1 = v; }
            if v > entry.2 { entry.2 = v; }
            entry.3 += 1;
        }
    }

    macro_rules! scan {
        ($ArrTy:ty) => {{
            let a = val.as_any().downcast_ref::<$ArrTy>()?;
            for i in 0..n {
                if k.is_null(i) { continue; }
                let kv = k.value(i);
                let vv = if a.is_null(i) { None } else { Some(a.value(i) as f64) };
                upsert(&mut acc, &mut order, kv, vv);
            }
        }};
    }
    match val.data_type() {
        DataType::Int32 => scan!(Int32Array),
        DataType::Int64 => scan!(Int64Array),
        DataType::Float32 => scan!(Float32Array),
        DataType::Float64 => scan!(Float64Array),
        _ => return None,
    }

    let val_is_float = matches!(val.data_type(), DataType::Float32 | DataType::Float64);
    let glen = order.len();

    // Build key column.
    let mut kb = Int64Builder::with_capacity(glen);
    for v in &order { kb.append_value(*v); }
    let key_arr: ArrayRef = Arc::new(kb.finish());

    let (val_arr, val_dt): (ArrayRef, DataType) = match op {
        4 => {
            // count → Int64
            let mut vb = Int64Builder::with_capacity(glen);
            for v in &order { vb.append_value(acc.get(v).unwrap().3); }
            (Arc::new(vb.finish()), DataType::Int64)
        }
        3 => {
            // mean → Float64
            let mut vb = Float64Builder::with_capacity(glen);
            for v in &order {
                let e = acc.get(v).unwrap();
                if e.3 == 0 { vb.append_null(); }
                else { vb.append_value(e.0 / e.3 as f64); }
            }
            (Arc::new(vb.finish()), DataType::Float64)
        }
        0 | 1 | 2 if val_is_float => {
            let mut vb = Float64Builder::with_capacity(glen);
            for v in &order {
                let e = acc.get(v).unwrap();
                if e.3 == 0 { vb.append_null(); }
                else {
                    let out = match op { 0 => e.0, 1 => e.1, 2 => e.2, _ => 0.0 };
                    vb.append_value(out);
                }
            }
            (Arc::new(vb.finish()), DataType::Float64)
        }
        0 | 1 | 2 => {
            let mut vb = Int64Builder::with_capacity(glen);
            for v in &order {
                let e = acc.get(v).unwrap();
                if e.3 == 0 { vb.append_null(); }
                else {
                    let out = match op { 0 => e.0 as i64, 1 => e.1 as i64, 2 => e.2 as i64, _ => 0 };
                    vb.append_value(out);
                }
            }
            (Arc::new(vb.finish()), DataType::Int64)
        }
        _ => return None,
    };

    let fields = vec![
        Field::new(key_name, DataType::Int64, false),
        Field::new(val_name, val_dt, true),
    ];
    let schema = Arc::new(Schema::new(fields));
    RecordBatch::try_new(schema, vec![key_arr, val_arr]).ok()
}

#[no_mangle]
pub unsafe extern "C" fn ar_compute_group_by(
    b: *const BatchHandle,
    key_col: c_int,
    value_col: c_int,
    agg_code: c_int,
) -> *mut BatchHandle {
    if b.is_null() {
        return ptr::null_mut();
    }
    let rb = &(*b).inner;
    if key_col < 0 || value_col < 0 {
        return ptr::null_mut();
    }
    let (kc, vc) = (key_col as usize, value_col as usize);
    if kc >= rb.num_columns() || vc >= rb.num_columns() {
        return ptr::null_mut();
    }
    if agg_code < 0 || agg_code > 4 {
        return ptr::null_mut();
    }
    let op = agg_code as u8;
    let key = rb.column(kc);
    let val = rb.column(vc);
    let n = rb.num_rows();

    // ── A4.1 fast path: Int64 key + numeric value, op != min/max on Utf8.
    // Single-pass accumulator into a `HashMap<i64, accumulator>` — skips
    // the bucket → take → agg_op → stringify → parse round-trip.
    if matches!(key.data_type(), DataType::Int64)
        && matches!(
            val.data_type(),
            DataType::Int64 | DataType::Int32 | DataType::Float32 | DataType::Float64
        )
    {
        let kname = rb.schema().field(kc).name().clone();
        let vname_op = match op {
            0 => "sum", 1 => "min", 2 => "max", 3 => "mean", 4 => "count", _ => "value",
        };
        let vname = format!("{}_{}", rb.schema().field(vc).name(), vname_op);
        if let Some(out) = group_by_int64_fast(rb, kc, vc, op, &kname, &vname) {
            return box_into_raw(BatchHandle { inner: out });
        }
    }

    // Build groups in first-seen order.
    let mut order_int: Vec<i64> = Vec::new();
    let mut order_str: Vec<String> = Vec::new();
    let mut buckets_int: HashMap<i64, Vec<usize>> = HashMap::new();
    let mut buckets_str: HashMap<String, Vec<usize>> = HashMap::new();

    let key_is_int;
    match key.data_type() {
        DataType::Int64 => {
            key_is_int = true;
            let k = key.as_any().downcast_ref::<Int64Array>().unwrap();
            for i in 0..n {
                if k.is_null(i) { continue; }
                let kv = k.value(i);
                if !buckets_int.contains_key(&kv) {
                    order_int.push(kv);
                    buckets_int.insert(kv, Vec::new());
                }
                buckets_int.get_mut(&kv).unwrap().push(i);
            }
        }
        DataType::Int32 => {
            key_is_int = true;
            let k = key.as_any().downcast_ref::<Int32Array>().unwrap();
            for i in 0..n {
                if k.is_null(i) { continue; }
                let kv = k.value(i) as i64;
                if !buckets_int.contains_key(&kv) {
                    order_int.push(kv);
                    buckets_int.insert(kv, Vec::new());
                }
                buckets_int.get_mut(&kv).unwrap().push(i);
            }
        }
        DataType::Utf8 => {
            key_is_int = false;
            let k = key.as_any().downcast_ref::<StringArray>().unwrap();
            for i in 0..n {
                if k.is_null(i) { continue; }
                let kv = k.value(i).to_string();
                if !buckets_str.contains_key(&kv) {
                    order_str.push(kv.clone());
                    buckets_str.insert(kv.clone(), Vec::new());
                }
                buckets_str.get_mut(&kv).unwrap().push(i);
            }
        }
        _ => return ptr::null_mut(),
    }
    let _ = cmp_str; // silence unused

    // For each group, materialize the value sub-array via take and call agg_op.
    let order_len = if key_is_int { order_int.len() } else { order_str.len() };
    let mut agg_strs: Vec<String> = Vec::with_capacity(order_len);
    let val_ref = val.clone();
    for gi in 0..order_len {
        let rows: &Vec<usize> = if key_is_int {
            buckets_int.get(&order_int[gi]).unwrap()
        } else {
            buckets_str.get(&order_str[gi]).unwrap()
        };
        // Build a UInt32 index array and take.
        let mut ib = UInt32Builder::with_capacity(rows.len());
        for r in rows {
            ib.append_value(*r as u32);
        }
        let idx_arr: ArrayRef = Arc::new(ib.finish());
        let sub = match arrow::compute::take(val_ref.as_ref(), idx_arr.as_ref(), None) {
            Ok(s) => s,
            Err(_) => return ptr::null_mut(),
        };
        agg_strs.push(agg_op(&sub, op));
    }

    // Decide value column type based on op + value column:
    //   count → Int64
    //   sum/min/max on int → Int64 (string in case of utf8 min/max)
    //   sum/min/max on float → Float64
    //   mean → Float64
    let val_dt = val.data_type();
    let val_is_float = matches!(val_dt, DataType::Float32 | DataType::Float64);
    let val_is_string = matches!(val_dt, DataType::Utf8);

    let value_array: ArrayRef;
    let value_dt: DataType;
    if op == 4 {
        // count → Int64
        let mut vb = Int64Builder::with_capacity(order_len);
        for s in &agg_strs {
            if s == "null" { vb.append_null(); } else { vb.append_value(s.parse::<i64>().unwrap_or(0)); }
        }
        value_array = Arc::new(vb.finish());
        value_dt = DataType::Int64;
    } else if op == 3 || val_is_float {
        // mean or float column → Float64
        let mut vb = Float64Builder::with_capacity(order_len);
        for s in &agg_strs {
            if s == "null" { vb.append_null(); } else { vb.append_value(s.parse::<f64>().unwrap_or(0.0)); }
        }
        value_array = Arc::new(vb.finish());
        value_dt = DataType::Float64;
    } else if val_is_string {
        // min/max on string → Utf8
        let mut vb = StringBuilder::with_capacity(order_len, order_len * 8);
        for s in &agg_strs {
            if s == "null" {
                vb.append_null();
            } else {
                // Strip surrounding quotes.
                let raw = if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
                    let inner = &s[1..s.len() - 1];
                    inner.replace("\\\"", "\"").replace("\\\\", "\\")
                } else {
                    s.clone()
                };
                vb.append_value(raw);
            }
        }
        value_array = Arc::new(vb.finish());
        value_dt = DataType::Utf8;
    } else {
        // sum/min/max on integer → Int64
        let mut vb = Int64Builder::with_capacity(order_len);
        for s in &agg_strs {
            if s == "null" { vb.append_null(); } else { vb.append_value(s.parse::<i64>().unwrap_or(0)); }
        }
        value_array = Arc::new(vb.finish());
        value_dt = DataType::Int64;
    }

    // Build key column.
    let key_array: ArrayRef;
    let key_dt: DataType;
    if key_is_int {
        let mut kb = Int64Builder::with_capacity(order_len);
        for v in &order_int { kb.append_value(*v); }
        key_array = Arc::new(kb.finish());
        key_dt = DataType::Int64;
    } else {
        let mut kb = StringBuilder::with_capacity(order_len, order_len * 8);
        for v in &order_str { kb.append_value(v); }
        key_array = Arc::new(kb.finish());
        key_dt = DataType::Utf8;
    }

    let key_name = rb.schema().field(kc).name().clone();
    let val_name = match op {
        0 => format!("{}_sum", rb.schema().field(vc).name()),
        1 => format!("{}_min", rb.schema().field(vc).name()),
        2 => format!("{}_max", rb.schema().field(vc).name()),
        3 => format!("{}_mean", rb.schema().field(vc).name()),
        4 => format!("{}_count", rb.schema().field(vc).name()),
        _ => "value".to_string(),
    };
    let fields = vec![
        Field::new(&key_name, key_dt, false),
        Field::new(&val_name, value_dt, true),
    ];
    let schema = Arc::new(Schema::new(fields));
    match RecordBatch::try_new(schema, vec![key_array, value_array]) {
        Ok(out) => box_into_raw(BatchHandle { inner: out }),
        Err(_) => ptr::null_mut(),
    }
}

// ── Hash join ──────────────────────────────────────────────────────
//
// Inner / Left / Right / Outer hash join on a single key column
// (Int64 or Utf8). Builds a hashmap on the right side, probes left.
// Resulting schema: left columns followed by right columns (excluding
// the right key column).

unsafe fn build_index_str(arr: &StringArray) -> HashMap<String, Vec<usize>> {
    let mut m: HashMap<String, Vec<usize>> = HashMap::new();
    for i in 0..arr.len() {
        if arr.is_null(i) { continue; }
        m.entry(arr.value(i).to_string()).or_insert_with(Vec::new).push(i);
    }
    m
}

// kind: 0=inner, 1=left, 2=right, 3=outer
#[no_mangle]
pub unsafe extern "C" fn ar_compute_hash_join(
    left: *const BatchHandle,
    right: *const BatchHandle,
    l_key: c_int,
    r_key: c_int,
    kind: c_int,
) -> *mut BatchHandle {
    if left.is_null() || right.is_null() {
        return ptr::null_mut();
    }
    let lrb = &(*left).inner;
    let rrb = &(*right).inner;
    let (lk, rk) = (l_key as usize, r_key as usize);
    if lk >= lrb.num_columns() || rk >= rrb.num_columns() {
        return ptr::null_mut();
    }
    let l_key_arr = lrb.column(lk);
    let r_key_arr = rrb.column(rk);
    if l_key_arr.data_type() != r_key_arr.data_type() {
        return ptr::null_mut();
    }

    // Collect (left_row, right_row) pairs; use -1 to mean "no match" on
    // the outer/left/right sides.
    //
    // A4.2: For Int64/Int32 keys we use a flat-chain hash index
    // (`head: HashMap<i64, i32>` + `next: Vec<i32>`) instead of the
    // earlier `HashMap<i64, Vec<usize>>`. This removes the per-unique-key
    // Vec allocation and avoids the (i64, i64) pair tuple — we push
    // directly into `l_sel`/`r_sel` as u32, which is the format
    // `arrow::compute::take` consumes. Inner-join (kind == 0) further
    // skips the `right_matched` bookkeeping and the no-match branch.
    let mut l_sel: Vec<u32> = Vec::new();
    let mut r_sel: Vec<u32> = Vec::new();
    // `had_null` is true once we've emitted any -1 sentinel into the
    // index arrays; in that case we build the take-indices via the
    // null-aware builder. Inner-join never sets it.
    let mut had_null: bool = false;
    let mut right_matched: Vec<bool> = if kind != 0 {
        vec![false; rrb.num_rows()]
    } else {
        Vec::new()
    };

    match l_key_arr.data_type() {
        DataType::Int64 | DataType::Int32 => {
            if !matches!(r_key_arr.data_type(), DataType::Int64 | DataType::Int32) {
                return ptr::null_mut();
            }

            // Pre-downcast both arrays to concrete primitive arrays so
            // the hot loops avoid per-row trait-object dispatch.
            #[inline(always)]
            fn extract_keys(arr: &ArrayRef) -> (Option<&Int64Array>, Option<&Int32Array>) {
                match arr.data_type() {
                    DataType::Int64 => (arr.as_any().downcast_ref::<Int64Array>(), None),
                    DataType::Int32 => (None, arr.as_any().downcast_ref::<Int32Array>()),
                    _ => (None, None),
                }
            }
            let (l64, l32) = extract_keys(l_key_arr);
            let (r64, r32) = extract_keys(r_key_arr);
            let l_len = lrb.num_rows();
            let r_len = rrb.num_rows();

            // Flat-chain build: `head[k]` is the highest right-row index
            // observed for key k; `next[i]` is the previous right-row
            // index sharing the same key (or -1 for end-of-chain).
            let mut head: FastHashMap<i64, i32> = FastHashMap::with_capacity(r_len);
            let mut next: Vec<i32> = vec![-1; r_len];
            for i in 0..r_len {
                let (k, is_null) = if let Some(a) = r64 {
                    (a.value(i), a.is_null(i))
                } else if let Some(a) = r32 {
                    (a.value(i) as i64, a.is_null(i))
                } else {
                    return ptr::null_mut();
                };
                if is_null { continue; }
                let prev = head.insert(k, i as i32).unwrap_or(-1);
                next[i] = prev;
            }

            // Probe. Inner-join path is split out for max speed: no
            // unmatched-row bookkeeping and no nullable index arrays.
            if kind == 0 {
                // Pre-size: 1:1 joins (common bench case) match l_len rows.
                l_sel.reserve(l_len);
                r_sel.reserve(l_len);
                for li in 0..l_len {
                    let (k, is_null) = if let Some(a) = l64 {
                        (a.value(li), a.is_null(li))
                    } else if let Some(a) = l32 {
                        (a.value(li) as i64, a.is_null(li))
                    } else {
                        return ptr::null_mut();
                    };
                    if is_null { continue; }
                    if let Some(&head_idx) = head.get(&k) {
                        let mut cur = head_idx;
                        while cur >= 0 {
                            l_sel.push(li as u32);
                            r_sel.push(cur as u32);
                            cur = next[cur as usize];
                        }
                    }
                }
            } else {
                // Left / Right / Outer: push i64 sentinels and convert
                // at the end. We re-use the same u32 buffers and a
                // parallel "null" flag tracked via had_null + storing
                // u32::MAX as a sentinel.
                for li in 0..l_len {
                    let (k, is_null) = if let Some(a) = l64 {
                        (a.value(li), a.is_null(li))
                    } else if let Some(a) = l32 {
                        (a.value(li) as i64, a.is_null(li))
                    } else {
                        return ptr::null_mut();
                    };
                    if is_null {
                        if kind == 1 || kind == 3 {
                            l_sel.push(li as u32);
                            r_sel.push(u32::MAX);
                            had_null = true;
                        }
                        continue;
                    }
                    if let Some(&head_idx) = head.get(&k) {
                        let mut cur = head_idx;
                        while cur >= 0 {
                            l_sel.push(li as u32);
                            r_sel.push(cur as u32);
                            right_matched[cur as usize] = true;
                            cur = next[cur as usize];
                        }
                    } else if kind == 1 || kind == 3 {
                        l_sel.push(li as u32);
                        r_sel.push(u32::MAX);
                        had_null = true;
                    }
                }
            }
        }
        DataType::Utf8 => {
            let l = l_key_arr.as_any().downcast_ref::<StringArray>().unwrap();
            let r = r_key_arr.as_any().downcast_ref::<StringArray>().unwrap();
            let idx = build_index_str(r);
            for li in 0..l.len() {
                if l.is_null(li) {
                    if kind == 1 || kind == 3 {
                        l_sel.push(li as u32);
                        r_sel.push(u32::MAX);
                        had_null = true;
                    }
                    continue;
                }
                let k = l.value(li);
                if let Some(rows) = idx.get(k) {
                    for r in rows {
                        l_sel.push(li as u32);
                        r_sel.push(*r as u32);
                        right_matched[*r] = true;
                    }
                } else if kind == 1 || kind == 3 {
                    l_sel.push(li as u32);
                    r_sel.push(u32::MAX);
                    had_null = true;
                }
            }
        }
        _ => return ptr::null_mut(),
    }

    if kind == 2 || kind == 3 {
        // Append unmatched right rows with left=null.
        for (ri, m) in right_matched.iter().enumerate() {
            if !m {
                l_sel.push(u32::MAX);
                r_sel.push(ri as u32);
                had_null = true;
            }
        }
    }

    // Materialize columns via arrow::compute::take. Build UInt32 index
    // arrays — for inner joins with no nulls we construct from Vec<u32>
    // directly (no per-element branch); otherwise the null-aware builder
    // converts u32::MAX sentinels into nulls.
    fn build_idx(sel: Vec<u32>, has_null: bool) -> ArrayRef {
        if !has_null {
            return Arc::new(UInt32Array::from(sel));
        }
        let mut b = UInt32Builder::with_capacity(sel.len());
        for s in &sel {
            if *s == u32::MAX { b.append_null(); } else { b.append_value(*s); }
        }
        Arc::new(b.finish())
    }
    let l_has_null = had_null && (kind == 2 || kind == 3);
    let r_has_null = had_null && (kind == 1 || kind == 3);
    let l_idx = build_idx(l_sel, l_has_null);
    let r_idx = build_idx(r_sel, r_has_null);

    let mut out_cols: Vec<ArrayRef> = Vec::new();
    let mut out_fields: Vec<Field> = Vec::new();
    for (i, f) in lrb.schema().fields().iter().enumerate() {
        let taken = match arrow::compute::take(lrb.column(i).as_ref(), l_idx.as_ref(), None) {
            Ok(t) => t,
            Err(_) => return ptr::null_mut(),
        };
        out_cols.push(taken);
        out_fields.push(Field::new(f.name(), f.data_type().clone(), true));
    }
    for (i, f) in rrb.schema().fields().iter().enumerate() {
        if i == rk { continue; }
        let taken = match arrow::compute::take(rrb.column(i).as_ref(), r_idx.as_ref(), None) {
            Ok(t) => t,
            Err(_) => return ptr::null_mut(),
        };
        out_cols.push(taken);
        // Disambiguate name collisions with a "right_" prefix when needed.
        let mut name = f.name().to_string();
        if lrb.schema().field_with_name(&name).is_ok() {
            name = format!("right_{}", name);
        }
        out_fields.push(Field::new(&name, f.data_type().clone(), true));
    }
    let schema = Arc::new(Schema::new(out_fields));
    match RecordBatch::try_new(schema, out_cols) {
        Ok(out) => box_into_raw(BatchHandle { inner: out }),
        Err(_) => ptr::null_mut(),
    }
}

// ── A4: Nested type constructors / accessors ───────────────────────
//
// List / LargeList / FixedSizeList / Struct / Dictionary are constructed
// from already-built child ArrayHandles rather than via the per-element
// Builder pattern, because their layout requires offsets / field maps
// that are easier to assemble on the Chuks side.

// Build a ListArray (large=0) or LargeListArray (large=1) from a child
// array and a contiguous offsets buffer (i64 values; for non-large the
// values are narrowed to i32). For N elements, n_offsets = N + 1.
#[no_mangle]
pub unsafe extern "C" fn ar_array_list_new(
    child: *const ArrayHandle,
    offsets: *const i64,
    n_offsets: c_int,
    large: c_int,
) -> *mut ArrayHandle {
    if child.is_null() || offsets.is_null() || n_offsets < 1 {
        return ptr::null_mut();
    }
    let n = n_offsets as usize;
    let slice = std::slice::from_raw_parts(offsets, n);
    let child_arr: ArrayRef = (*child).inner.clone();
    let field = Arc::new(Field::new("item", child_arr.data_type().clone(), true));
    if large != 0 {
        let off64: Vec<i64> = slice.to_vec();
        let offset_buf = OffsetBuffer::new(ScalarBuffer::from(off64));
        match LargeListArray::try_new(field, offset_buf, child_arr, None) {
            Ok(a) => box_into_raw(ArrayHandle { inner: Arc::new(a) }),
            Err(_) => ptr::null_mut(),
        }
    } else {
        let off32: Vec<i32> = slice.iter().map(|x| *x as i32).collect();
        let offset_buf = OffsetBuffer::new(ScalarBuffer::from(off32));
        match ListArray::try_new(field, offset_buf, child_arr, None) {
            Ok(a) => box_into_raw(ArrayHandle { inner: Arc::new(a) }),
            Err(_) => ptr::null_mut(),
        }
    }
}

// Build a FixedSizeListArray with each element having exactly `size`
// values taken from child. child.len() must be divisible by size.
#[no_mangle]
pub unsafe extern "C" fn ar_array_fixed_size_list_new(
    child: *const ArrayHandle,
    size: c_int,
) -> *mut ArrayHandle {
    if child.is_null() || size <= 0 {
        return ptr::null_mut();
    }
    let child_arr: ArrayRef = (*child).inner.clone();
    let field = Arc::new(Field::new("item", child_arr.data_type().clone(), true));
    match FixedSizeListArray::try_new(field, size, child_arr, None) {
        Ok(a) => box_into_raw(ArrayHandle { inner: Arc::new(a) }),
        Err(_) => ptr::null_mut(),
    }
}

// Return the child values array for a List / LargeList / FixedSizeList.
#[no_mangle]
pub unsafe extern "C" fn ar_array_list_child(a: *const ArrayHandle) -> *mut ArrayHandle {
    if a.is_null() {
        return ptr::null_mut();
    }
    let arr = &(*a).inner;
    let values: ArrayRef = match arr.data_type() {
        DataType::List(_) => arr
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap()
            .values()
            .clone(),
        DataType::LargeList(_) => arr
            .as_any()
            .downcast_ref::<LargeListArray>()
            .unwrap()
            .values()
            .clone(),
        DataType::FixedSizeList(_, _) => arr
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap()
            .values()
            .clone(),
        _ => return ptr::null_mut(),
    };
    box_into_raw(ArrayHandle { inner: values })
}

// Length (number of child values) of the i-th list element.
#[no_mangle]
pub unsafe extern "C" fn ar_array_list_value_len(a: *const ArrayHandle, i: c_int) -> c_int {
    if a.is_null() || i < 0 {
        return -1;
    }
    let arr = &(*a).inner;
    let idx = i as usize;
    if idx >= arr.len() {
        return -1;
    }
    match arr.data_type() {
        DataType::List(_) => arr
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap()
            .value_length(idx),
        DataType::LargeList(_) => arr
            .as_any()
            .downcast_ref::<LargeListArray>()
            .unwrap()
            .value_length(idx) as i32,
        DataType::FixedSizeList(_, sz) => *sz,
        _ => return -1,
    }
}

// ── Struct builder ─────────────────────────────────────────────────
//
// Build a StructArray by registering (field_name, child_array) pairs and
// then finishing into an Array. All children must have the same length.

pub struct StructBuilderHandle {
    fields: Vec<Arc<Field>>,
    arrays: Vec<ArrayRef>,
}

#[no_mangle]
pub unsafe extern "C" fn ar_struct_builder_new() -> *mut StructBuilderHandle {
    box_into_raw(StructBuilderHandle {
        fields: Vec::new(),
        arrays: Vec::new(),
    })
}

#[no_mangle]
pub unsafe extern "C" fn ar_struct_builder_add_field(
    h: *mut StructBuilderHandle,
    name: *const c_char,
    child: *const ArrayHandle,
) -> c_int {
    if h.is_null() || child.is_null() {
        return -1;
    }
    let n = match cstr_to_str(name) {
        Some(v) => v.to_string(),
        None => return -3,
    };
    let child_arr: ArrayRef = (*child).inner.clone();
    let f = Arc::new(Field::new(n, child_arr.data_type().clone(), true));
    (*h).fields.push(f);
    (*h).arrays.push(child_arr);
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_struct_builder_finish(
    h: *mut StructBuilderHandle,
) -> *mut ArrayHandle {
    if h.is_null() {
        return ptr::null_mut();
    }
    let bx = Box::from_raw(h);
    let fields_vec: Vec<Arc<Field>> = bx.fields;
    let arrays_vec: Vec<ArrayRef> = bx.arrays;
    if fields_vec.is_empty() {
        return ptr::null_mut();
    }
    let fields: arrow::datatypes::Fields = fields_vec.into();
    match StructArray::try_new(fields, arrays_vec, None) {
        Ok(a) => box_into_raw(ArrayHandle { inner: Arc::new(a) }),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_struct_builder_free(h: *mut StructBuilderHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_struct_n_fields(a: *const ArrayHandle) -> c_int {
    if a.is_null() {
        return -1;
    }
    match (*a).inner.data_type() {
        DataType::Struct(fs) => fs.len() as c_int,
        _ => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_struct_field_name(
    a: *const ArrayHandle,
    i: c_int,
) -> *mut c_char {
    if a.is_null() || i < 0 {
        return ptr::null_mut();
    }
    let arr = &(*a).inner;
    match arr.data_type() {
        DataType::Struct(fs) => {
            let idx = i as usize;
            if idx >= fs.len() {
                return ptr::null_mut();
            }
            ret_cstr(fs[idx].name().to_string())
        }
        _ => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_struct_field(
    a: *const ArrayHandle,
    i: c_int,
) -> *mut ArrayHandle {
    if a.is_null() || i < 0 {
        return ptr::null_mut();
    }
    let arr = &(*a).inner;
    let sa = match arr.as_any().downcast_ref::<StructArray>() {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let idx = i as usize;
    if idx >= sa.num_columns() {
        return ptr::null_mut();
    }
    box_into_raw(ArrayHandle { inner: sa.column(idx).clone() })
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_struct_field_by_name(
    a: *const ArrayHandle,
    name: *const c_char,
) -> *mut ArrayHandle {
    if a.is_null() {
        return ptr::null_mut();
    }
    let arr = &(*a).inner;
    let sa = match arr.as_any().downcast_ref::<StructArray>() {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let n = match cstr_to_str(name) {
        Some(v) => v,
        None => return ptr::null_mut(),
    };
    match sa.column_by_name(n) {
        Some(col) => box_into_raw(ArrayHandle { inner: col.clone() }),
        None => ptr::null_mut(),
    }
}

// ── Dictionary ────────────────────────────────────────────────────
//
// Build a DictionaryArray. As of v1.1.0 the index column may be any
// signed or unsigned integer type (Int8/16/32/64 / UInt8/16/32/64);
// the values column is arbitrary (most commonly Utf8 / string for
// low-cardinality columns).

#[no_mangle]
pub unsafe extern "C" fn ar_array_dictionary_new(
    indices: *const ArrayHandle,
    values: *const ArrayHandle,
) -> *mut ArrayHandle {
    if indices.is_null() || values.is_null() {
        return ptr::null_mut();
    }
    let ind = &(*indices).inner;
    let vals = &(*values).inner;
    macro_rules! build {
        ($kt:ty, $arr:ty) => {{
            let ind_arr = match ind.as_any().downcast_ref::<$arr>() {
                Some(a) => a.clone(),
                None => return ptr::null_mut(),
            };
            match DictionaryArray::<$kt>::try_new(ind_arr, vals.clone()) {
                Ok(a) => box_into_raw(ArrayHandle { inner: Arc::new(a) }),
                Err(_) => ptr::null_mut(),
            }
        }};
    }
    match ind.data_type() {
        DataType::Int8 => build!(arrow::datatypes::Int8Type, Int8Array),
        DataType::Int16 => build!(arrow::datatypes::Int16Type, Int16Array),
        DataType::Int32 => build!(arrow::datatypes::Int32Type, Int32Array),
        DataType::Int64 => build!(arrow::datatypes::Int64Type, Int64Array),
        DataType::UInt8 => build!(arrow::datatypes::UInt8Type, UInt8Array),
        DataType::UInt16 => build!(arrow::datatypes::UInt16Type, UInt16Array),
        DataType::UInt32 => build!(arrow::datatypes::UInt32Type, UInt32Array),
        DataType::UInt64 => build!(arrow::datatypes::UInt64Type, UInt64Array),
        _ => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_dictionary_indices(
    a: *const ArrayHandle,
) -> *mut ArrayHandle {
    if a.is_null() {
        return ptr::null_mut();
    }
    let arr = &(*a).inner;
    macro_rules! try_keys {
        ($kt:ty) => {{
            if let Some(d) = arr.as_any().downcast_ref::<DictionaryArray<$kt>>() {
                let keys = d.keys().clone();
                return box_into_raw(ArrayHandle { inner: Arc::new(keys) });
            }
        }};
    }
    try_keys!(arrow::datatypes::Int8Type);
    try_keys!(arrow::datatypes::Int16Type);
    try_keys!(arrow::datatypes::Int32Type);
    try_keys!(arrow::datatypes::Int64Type);
    try_keys!(arrow::datatypes::UInt8Type);
    try_keys!(arrow::datatypes::UInt16Type);
    try_keys!(arrow::datatypes::UInt32Type);
    try_keys!(arrow::datatypes::UInt64Type);
    ptr::null_mut()
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_dictionary_values(
    a: *const ArrayHandle,
) -> *mut ArrayHandle {
    if a.is_null() {
        return ptr::null_mut();
    }
    let arr = &(*a).inner;
    macro_rules! try_values {
        ($kt:ty) => {{
            if let Some(d) = arr.as_any().downcast_ref::<DictionaryArray<$kt>>() {
                return box_into_raw(ArrayHandle { inner: d.values().clone() });
            }
        }};
    }
    try_values!(arrow::datatypes::Int8Type);
    try_values!(arrow::datatypes::Int16Type);
    try_values!(arrow::datatypes::Int32Type);
    try_values!(arrow::datatypes::Int64Type);
    try_values!(arrow::datatypes::UInt8Type);
    try_values!(arrow::datatypes::UInt16Type);
    try_values!(arrow::datatypes::UInt32Type);
    try_values!(arrow::datatypes::UInt64Type);
    ptr::null_mut()
}

// ── A4.2: Map + Union arrays ───────────────────────────────────────
//
// Map<K,V> is laid out as List<Struct{keys: K (non-null), values: V}>.
// `keys` and `values` are equal-length child arrays; `offsets` is a
// contiguous i32 buffer (N+1 entries for N map rows). `keys_sorted`
// is a flag stored on the type, not enforced.

#[no_mangle]
pub unsafe extern "C" fn ar_array_map_new(
    keys: *const ArrayHandle,
    values: *const ArrayHandle,
    offsets: *const i64,
    n_offsets: c_int,
    keys_sorted: c_int,
) -> *mut ArrayHandle {
    if keys.is_null() || values.is_null() || offsets.is_null() || n_offsets < 1 {
        return ptr::null_mut();
    }
    let n = n_offsets as usize;
    let off_slice = std::slice::from_raw_parts(offsets, n);
    let keys_arr: ArrayRef = (*keys).inner.clone();
    let values_arr: ArrayRef = (*values).inner.clone();
    if keys_arr.len() != values_arr.len() {
        return ptr::null_mut();
    }
    let entries_fields: Vec<Field> = vec![
        Field::new("keys", keys_arr.data_type().clone(), false),
        Field::new("values", values_arr.data_type().clone(), true),
    ];
    let entries_dt = DataType::Struct(entries_fields.clone().into());
    let entries_field = Arc::new(Field::new("entries", entries_dt.clone(), false));

    // Build the entries StructArray.
    let entries_struct = match StructArray::try_new(
        entries_fields.into(),
        vec![keys_arr, values_arr],
        None,
    ) {
        Ok(s) => s,
        Err(_) => return ptr::null_mut(),
    };
    let off32: Vec<i32> = off_slice.iter().map(|x| *x as i32).collect();
    let offset_buf = OffsetBuffer::new(ScalarBuffer::from(off32));
    match MapArray::try_new(
        entries_field,
        offset_buf,
        entries_struct,
        None,
        keys_sorted != 0,
    ) {
        Ok(a) => box_into_raw(ArrayHandle { inner: Arc::new(a) }),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_map_keys(a: *const ArrayHandle) -> *mut ArrayHandle {
    if a.is_null() { return ptr::null_mut(); }
    let arr = &(*a).inner;
    let m = match arr.as_any().downcast_ref::<MapArray>() {
        Some(m) => m,
        None => return ptr::null_mut(),
    };
    box_into_raw(ArrayHandle { inner: m.keys().clone() })
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_map_values(a: *const ArrayHandle) -> *mut ArrayHandle {
    if a.is_null() { return ptr::null_mut(); }
    let arr = &(*a).inner;
    let m = match arr.as_any().downcast_ref::<MapArray>() {
        Some(m) => m,
        None => return ptr::null_mut(),
    };
    box_into_raw(ArrayHandle { inner: m.values().clone() })
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_map_value_len(a: *const ArrayHandle, i: c_int) -> c_int {
    if a.is_null() || i < 0 { return -1; }
    let arr = &(*a).inner;
    let m = match arr.as_any().downcast_ref::<MapArray>() {
        Some(m) => m,
        None => return -1,
    };
    let i = i as usize;
    if i >= m.len() { return -1; }
    m.value_length(i)
}

// UnionArray (sparse): every child has the same length as the parent;
// `type_ids[i]` selects which child slot row i comes from. We use a
// builder pattern (mirroring the struct builder) so Chuks code can
// register one (name, child) pair per call rather than having to
// build an array of opaque pointers — its FFI surface only exposes
// int64/double slice writes.
//
// Type IDs are auto-assigned 0..n in registration order. The caller
// supplies the per-row type_ids buffer (one i8 per row, packed as i64
// for transport from Chuks → C, downcast inside).

pub struct UnionBuilderHandle {
    fields: Vec<(i8, Arc<Field>)>,
    arrays: Vec<ArrayRef>,
}

#[no_mangle]
pub unsafe extern "C" fn ar_union_builder_new() -> *mut UnionBuilderHandle {
    box_into_raw(UnionBuilderHandle {
        fields: Vec::new(),
        arrays: Vec::new(),
    })
}

#[no_mangle]
pub unsafe extern "C" fn ar_union_builder_add_field(
    h: *mut UnionBuilderHandle,
    name: *const c_char,
    child: *const ArrayHandle,
) -> c_int {
    if h.is_null() || child.is_null() {
        return -1;
    }
    let n = match cstr_to_str(name) {
        Some(v) => v.to_string(),
        None => return -3,
    };
    let child_arr: ArrayRef = (*child).inner.clone();
    let tid = (*h).fields.len() as i8;
    let f = Arc::new(Field::new(n, child_arr.data_type().clone(), true));
    (*h).fields.push((tid, f));
    (*h).arrays.push(child_arr);
    0
}

#[no_mangle]
pub unsafe extern "C" fn ar_union_builder_finish_sparse(
    h: *mut UnionBuilderHandle,
    type_ids: *const i64,
    n_rows: c_int,
) -> *mut ArrayHandle {
    if h.is_null() || type_ids.is_null() || n_rows < 0 {
        return ptr::null_mut();
    }
    let bx = Box::from_raw(h);
    if bx.fields.is_empty() {
        return ptr::null_mut();
    }
    // Sparse: every child must have the same length as n_rows.
    for ch in &bx.arrays {
        if ch.len() != n_rows as usize {
            return ptr::null_mut();
        }
    }
    let union_fields = UnionFields::from_iter(bx.fields);
    let tid_slice = std::slice::from_raw_parts(type_ids, n_rows as usize);
    let tid_i8: Vec<i8> = tid_slice.iter().map(|x| *x as i8).collect();
    let tid_buf = ScalarBuffer::from(tid_i8);
    match UnionArray::try_new(union_fields, tid_buf, None, bx.arrays) {
        Ok(a) => box_into_raw(ArrayHandle { inner: Arc::new(a) }),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_union_builder_free(h: *mut UnionBuilderHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_union_n_fields(a: *const ArrayHandle) -> c_int {
    if a.is_null() { return -1; }
    let arr = &(*a).inner;
    let _ = match arr.as_any().downcast_ref::<UnionArray>() {
        Some(u) => u,
        None => return -1,
    };
    match arr.data_type() {
        DataType::Union(fields, _) => fields.len() as c_int,
        _ => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_union_field_name(a: *const ArrayHandle, i: c_int) -> *mut c_char {
    if a.is_null() || i < 0 { return ptr::null_mut(); }
    let arr = &(*a).inner;
    let _ = match arr.as_any().downcast_ref::<UnionArray>() {
        Some(u) => u,
        None => return ptr::null_mut(),
    };
    if let DataType::Union(fields, _) = arr.data_type() {
        let idx = i as usize;
        if idx >= fields.len() { return ptr::null_mut(); }
        let (_, f) = fields.iter().nth(idx).unwrap();
        return ret_cstr(f.name().clone());
    }
    ptr::null_mut()
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_union_field(a: *const ArrayHandle, i: c_int) -> *mut ArrayHandle {
    if a.is_null() || i < 0 { return ptr::null_mut(); }
    let arr = &(*a).inner;
    let u = match arr.as_any().downcast_ref::<UnionArray>() {
        Some(u) => u,
        None => return ptr::null_mut(),
    };
    box_into_raw(ArrayHandle { inner: u.child(i as i8).clone() })
}

#[no_mangle]
pub unsafe extern "C" fn ar_array_union_type_id_at(a: *const ArrayHandle, i: c_int) -> c_int {
    if a.is_null() || i < 0 { return -1; }
    let arr = &(*a).inner;
    let u = match arr.as_any().downcast_ref::<UnionArray>() {
        Some(u) => u,
        None => return -1,
    };
    if i as usize >= u.len() { return -1; }
    u.type_id(i as usize) as c_int
}

// ── String release ─────────────────────────────────────────────────

#[no_mangle]
pub unsafe extern "C" fn ar_free_string(p: *mut c_char) {
    if !p.is_null() {
        drop(CString::from_raw(p));
    }
}

// ── Version ────────────────────────────────────────────────────────

#[no_mangle]
pub extern "C" fn ar_version() -> *mut c_char {
    ret_cstr("chuks_arrow_shim 1.1.0 (arrow-rs 53)".to_string())
}

// ══════════════════════════════════════════════════════════════════
// Phase A5 — Parquet bridge
// ══════════════════════════════════════════════════════════════════
//
// Reads/writes Arrow Tables to/from the Parquet columnar file format
// using the `parquet` crate's Arrow integration. Compression codecs:
//   ""/"none", "snappy", "gzip", "lz4", "zstd", "brotli"

use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

fn parse_pq_codec(s: &str) -> Result<Compression, c_int> {
    match s {
        "" | "none" | "uncompressed" | "UNCOMPRESSED" => Ok(Compression::UNCOMPRESSED),
        "snappy" | "SNAPPY" => Ok(Compression::SNAPPY),
        "gzip" | "GZIP" => Ok(Compression::GZIP(Default::default())),
        "lz4" | "LZ4" => Ok(Compression::LZ4),
        "lz4_raw" | "LZ4_RAW" => Ok(Compression::LZ4_RAW),
        "zstd" | "ZSTD" => Ok(Compression::ZSTD(Default::default())),
        "brotli" | "BROTLI" => Ok(Compression::BROTLI(Default::default())),
        _ => Err(-6),
    }
}

/// Write Table to Parquet file at `path` with optional compression.
/// Returns 0 on success; -1 bad arg, -2 file create, -3 writer init,
/// -4 write batch, -5 close, -6 unknown codec.
#[no_mangle]
pub unsafe extern "C" fn ar_table_write_parquet(
    t: *const TableHandle,
    path: *const c_char,
    codec: *const c_char,
) -> c_int {
    if t.is_null() || path.is_null() {
        return -1;
    }
    let p = match cstr_to_str(path) {
        Some(s) => s,
        None => return -1,
    };
    let codec_str = if codec.is_null() {
        ""
    } else {
        cstr_to_str(codec).unwrap_or("")
    };
    let compression = match parse_pq_codec(codec_str) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let file = match File::create(p) {
        Ok(f) => f,
        Err(_) => return -2,
    };
    let props = WriterProperties::builder()
        .set_compression(compression)
        .build();
    let mut writer = match ArrowWriter::try_new(file, (*t).schema.clone(), Some(props)) {
        Ok(w) => w,
        Err(_) => return -3,
    };
    for batch in (*t).batches.iter() {
        if writer.write(batch).is_err() {
            return -4;
        }
    }
    if writer.close().is_err() {
        return -5;
    }
    0
}

/// Read a Parquet file from `path` and materialize it as a Table.
/// Returns NULL on any failure.
#[no_mangle]
pub unsafe extern "C" fn ar_table_read_parquet(path: *const c_char) -> *mut TableHandle {
    let p = match cstr_to_str(path) {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let file = match File::open(p) {
        Ok(f) => f,
        Err(_) => return ptr::null_mut(),
    };
    let builder = match ParquetRecordBatchReaderBuilder::try_new(file) {
        Ok(b) => b,
        Err(_) => return ptr::null_mut(),
    };
    let schema = builder.schema().clone();
    let reader = match builder.build() {
        Ok(r) => r,
        Err(_) => return ptr::null_mut(),
    };
    let mut batches: Vec<RecordBatch> = Vec::new();
    for b in reader {
        match b {
            Ok(rb) => batches.push(rb),
            Err(_) => return ptr::null_mut(),
        }
    }
    box_into_raw(TableHandle { schema, batches })
}

/// Read a Parquet file with a row-group limit. `max_row_groups < 0` = all.
/// Useful for previews / sampling huge files cheaply.
#[no_mangle]
pub unsafe extern "C" fn ar_table_read_parquet_limited(
    path: *const c_char,
    max_row_groups: c_int,
) -> *mut TableHandle {
    let p = match cstr_to_str(path) {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let file = match File::open(p) {
        Ok(f) => f,
        Err(_) => return ptr::null_mut(),
    };
    let builder = match ParquetRecordBatchReaderBuilder::try_new(file) {
        Ok(b) => b,
        Err(_) => return ptr::null_mut(),
    };
    let schema = builder.schema().clone();
    let total_rg = builder.metadata().num_row_groups();
    let take = if max_row_groups < 0 {
        total_rg
    } else {
        (max_row_groups as usize).min(total_rg)
    };
    let groups: Vec<usize> = (0..take).collect();
    let reader = match builder.with_row_groups(groups).build() {
        Ok(r) => r,
        Err(_) => return ptr::null_mut(),
    };
    let mut batches: Vec<RecordBatch> = Vec::new();
    for b in reader {
        match b {
            Ok(rb) => batches.push(rb),
            Err(_) => return ptr::null_mut(),
        }
    }
    box_into_raw(TableHandle { schema, batches })
}

/// Inspect a Parquet file's metadata without reading data.
/// Returns a JSON string the caller frees with `ar_free_string`:
///   { "num_rows": N, "num_row_groups": G, "num_columns": C,
///     "version": V, "created_by": "...", "schema": "<arrow-schema-debug>" }
/// NULL on failure.
#[no_mangle]
pub unsafe extern "C" fn ar_parquet_metadata(path: *const c_char) -> *mut c_char {
    let p = match cstr_to_str(path) {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let file = match File::open(p) {
        Ok(f) => f,
        Err(_) => return ptr::null_mut(),
    };
    let builder = match ParquetRecordBatchReaderBuilder::try_new(file) {
        Ok(b) => b,
        Err(_) => return ptr::null_mut(),
    };
    let meta = builder.metadata();
    let file_meta = meta.file_metadata();
    let num_rows = file_meta.num_rows();
    let num_rg = meta.num_row_groups();
    let num_cols = file_meta.schema_descr().num_columns();
    let version = file_meta.version();
    let created = file_meta.created_by().unwrap_or("");
    let schema_dbg = format!("{:?}", builder.schema());
    // Hand-built JSON so we avoid a serde dep.
    fn esc(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 2);
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out
    }
    let json = format!(
        "{{\"num_rows\":{},\"num_row_groups\":{},\"num_columns\":{},\"version\":{},\"created_by\":\"{}\",\"schema\":\"{}\"}}",
        num_rows, num_rg, num_cols, version, esc(created), esc(&schema_dbg)
    );
    ret_cstr(json)
}

// ══════════════════════════════════════════════════════════════════
// Phase A5 — Flight RPC (Arrow over gRPC)
// ══════════════════════════════════════════════════════════════════
//
// In-process server + client. The shim owns a multi-thread Tokio
// runtime (created lazily on first use) and one server handle per
// running endpoint.
//
// API surface:
//   server: ar_flight_server_start(addr) → handle; put/get tables
//           registered against a ticket name via
//           ar_flight_server_put(h, "t1", table); ar_flight_server_stop.
//   client: ar_flight_client_connect(addr); do_get(ticket) → Table;
//           do_put(ticket, table); list_flights → JSON; close.

use arrow_flight::flight_service_server::{FlightService, FlightServiceServer};
use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::{
    Action, ActionType, Criteria, Empty, FlightData, FlightDescriptor, FlightInfo, HandshakeRequest,
    HandshakeResponse, PutResult, SchemaResult, Ticket,
};
use arrow_flight::utils::{batches_to_flight_data, flight_data_to_arrow_batch};
use futures::stream::{self, BoxStream, StreamExt};
use std::collections::HashMap as StdHashMap;
use std::net::SocketAddr;
use std::sync::Mutex;
use tokio::runtime::Runtime;
use tokio::sync::oneshot;
use tonic::transport::{Channel, Server};
use tonic::{Request, Response, Status, Streaming};

// One runtime per process, lazily initialized.
static FLIGHT_RT: std::sync::OnceLock<Runtime> = std::sync::OnceLock::new();
fn flight_rt() -> &'static Runtime {
    FLIGHT_RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .worker_threads(2)
            .build()
            .expect("flight tokio runtime init")
    })
}

// Server state: thread-safe map of ticket-name → (schema, batches).
type FlightStore = Arc<Mutex<StdHashMap<String, (Arc<Schema>, Vec<RecordBatch>)>>>;

#[derive(Clone)]
struct FlightSvc {
    store: FlightStore,
}

#[tonic::async_trait]
impl FlightService for FlightSvc {
    type HandshakeStream = BoxStream<'static, Result<HandshakeResponse, Status>>;
    type ListFlightsStream = BoxStream<'static, Result<FlightInfo, Status>>;
    type DoGetStream = BoxStream<'static, Result<FlightData, Status>>;
    type DoPutStream = BoxStream<'static, Result<PutResult, Status>>;
    type DoActionStream = BoxStream<'static, Result<arrow_flight::Result, Status>>;
    type ListActionsStream = BoxStream<'static, Result<ActionType, Status>>;
    type DoExchangeStream = BoxStream<'static, Result<FlightData, Status>>;

    async fn handshake(
        &self,
        _r: Request<Streaming<HandshakeRequest>>,
    ) -> Result<Response<Self::HandshakeStream>, Status> {
        let s = stream::empty();
        Ok(Response::new(Box::pin(s)))
    }

    async fn list_flights(
        &self,
        _r: Request<Criteria>,
    ) -> Result<Response<Self::ListFlightsStream>, Status> {
        let store = self.store.lock().unwrap();
        let infos: Vec<Result<FlightInfo, Status>> = store
            .iter()
            .map(|(name, (schema, batches))| {
                let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
                let desc = FlightDescriptor::new_path(vec![name.clone()]);
                let mut info = FlightInfo::new()
                    .with_descriptor(desc)
                    .with_total_records(total_rows as i64);
                if let Ok(i) = info.clone().try_with_schema(schema.as_ref()) {
                    info = i;
                }
                Ok(info)
            })
            .collect();
        Ok(Response::new(Box::pin(stream::iter(infos))))
    }

    async fn get_flight_info(
        &self,
        r: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let desc = r.into_inner();
        let name = desc.path.get(0).cloned().unwrap_or_default();
        let store = self.store.lock().unwrap();
        match store.get(&name) {
            Some((schema, batches)) => {
                let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
                let mut info = FlightInfo::new()
                    .with_descriptor(desc)
                    .with_total_records(total_rows as i64);
                if let Ok(i) = info.clone().try_with_schema(schema.as_ref()) {
                    info = i;
                }
                Ok(Response::new(info))
            }
            None => Err(Status::not_found(format!("ticket not found: {}", name))),
        }
    }

    async fn get_schema(
        &self,
        r: Request<FlightDescriptor>,
    ) -> Result<Response<SchemaResult>, Status> {
        let desc = r.into_inner();
        let name = desc.path.get(0).cloned().unwrap_or_default();
        let store = self.store.lock().unwrap();
        match store.get(&name) {
            Some((schema, _)) => {
                let opts = arrow::ipc::writer::IpcWriteOptions::default();
                let res: SchemaResult = arrow_flight::SchemaAsIpc::new(schema.as_ref(), &opts)
                    .try_into()
                    .map_err(|e| Status::internal(format!("schema encode: {e}")))?;
                Ok(Response::new(res))
            }
            None => Err(Status::not_found(format!("ticket not found: {}", name))),
        }
    }

    async fn do_get(
        &self,
        r: Request<Ticket>,
    ) -> Result<Response<Self::DoGetStream>, Status> {
        let t = r.into_inner();
        let name = String::from_utf8_lossy(&t.ticket).to_string();
        let store = self.store.lock().unwrap();
        let (schema, batches) = match store.get(&name) {
            Some(v) => (v.0.clone(), v.1.clone()),
            None => return Err(Status::not_found(format!("ticket not found: {}", name))),
        };
        drop(store);
        let opts = arrow::ipc::writer::IpcWriteOptions::default();
        let data = batches_to_flight_data(schema.as_ref(), batches)
            .map_err(|e| Status::internal(format!("encode: {e}")))?;
        // batches_to_flight_data uses default opts; that's fine.
        let _ = opts;
        let items: Vec<Result<FlightData, Status>> = data.into_iter().map(Ok).collect();
        Ok(Response::new(Box::pin(stream::iter(items))))
    }

    async fn do_put(
        &self,
        r: Request<Streaming<FlightData>>,
    ) -> Result<Response<Self::DoPutStream>, Status> {
        let mut inbound = r.into_inner();
        // First message: schema. Subsequent: record batches.
        let first = inbound.next().await.ok_or_else(|| {
            Status::invalid_argument("do_put: empty stream")
        })??;
        // Decode descriptor → ticket name.
        let name = first
            .flight_descriptor
            .as_ref()
            .and_then(|d| d.path.get(0).cloned())
            .unwrap_or_default();
        let schema = Arc::new(
            Schema::try_from(&first)
                .map_err(|e| Status::invalid_argument(format!("schema decode: {e}")))?,
        );
        let mut batches: Vec<RecordBatch> = Vec::new();
        let dict_tracker: StdHashMap<i64, ArrayRef> = StdHashMap::new();
        while let Some(msg) = inbound.next().await {
            let fd = msg?;
            let batch = flight_data_to_arrow_batch(&fd, schema.clone(), &dict_tracker)
                .map_err(|e| Status::invalid_argument(format!("batch decode: {e}")))?;
            batches.push(batch);
        }
        {
            let mut store = self.store.lock().unwrap();
            store.insert(name, (schema, batches));
        }
        let s = stream::empty::<Result<PutResult, Status>>();
        Ok(Response::new(Box::pin(s)))
    }

    async fn do_action(
        &self,
        _r: Request<Action>,
    ) -> Result<Response<Self::DoActionStream>, Status> {
        Err(Status::unimplemented("do_action"))
    }

    async fn list_actions(
        &self,
        _r: Request<Empty>,
    ) -> Result<Response<Self::ListActionsStream>, Status> {
        Ok(Response::new(Box::pin(stream::empty())))
    }

    async fn do_exchange(
        &self,
        _r: Request<Streaming<FlightData>>,
    ) -> Result<Response<Self::DoExchangeStream>, Status> {
        Err(Status::unimplemented("do_exchange"))
    }

    async fn poll_flight_info(
        &self,
        _r: Request<FlightDescriptor>,
    ) -> Result<Response<arrow_flight::PollInfo>, Status> {
        Err(Status::unimplemented("poll_flight_info"))
    }
}

pub struct FlightServerHandle {
    store: FlightStore,
    addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
}

/// Start a Flight server bound to `addr` (e.g. "127.0.0.1:50051").
/// Returns NULL on bind failure. Caller frees with `ar_flight_server_stop`.
#[no_mangle]
pub unsafe extern "C" fn ar_flight_server_start(
    addr: *const c_char,
) -> *mut FlightServerHandle {
    let a = match cstr_to_str(addr) {
        Some(s) => s,
        None => return ptr::null_mut(),
    };
    let sock: SocketAddr = match a.parse() {
        Ok(s) => s,
        Err(_) => return ptr::null_mut(),
    };
    let store: FlightStore = Arc::new(Mutex::new(StdHashMap::new()));
    let svc = FlightSvc { store: store.clone() };
    let (tx, rx) = oneshot::channel::<()>();

    // Bind synchronously so we can report bind errors back to the caller.
    let rt = flight_rt();
    let listener = match rt.block_on(async { tokio::net::TcpListener::bind(sock).await }) {
        Ok(l) => l,
        Err(_) => return ptr::null_mut(),
    };
    let bound_addr = listener.local_addr().unwrap_or(sock);
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    rt.spawn(async move {
        let _ = Server::builder()
            .add_service(FlightServiceServer::new(svc))
            .serve_with_incoming_shutdown(incoming, async move {
                let _ = rx.await;
            })
            .await;
    });
    box_into_raw(FlightServerHandle {
        store,
        addr: bound_addr,
        shutdown: Some(tx),
    })
}

/// Get the actual bound address (useful when `addr` used port 0).
#[no_mangle]
pub unsafe extern "C" fn ar_flight_server_addr(
    h: *const FlightServerHandle,
) -> *mut c_char {
    if h.is_null() {
        return ptr::null_mut();
    }
    ret_cstr((*h).addr.to_string())
}

/// Register `table` against `ticket` (a UTF-8 string) on the server's store.
/// Returns 0 ok, -1 bad arg.
#[no_mangle]
pub unsafe extern "C" fn ar_flight_server_put(
    h: *const FlightServerHandle,
    ticket: *const c_char,
    table: *const TableHandle,
) -> c_int {
    if h.is_null() || ticket.is_null() || table.is_null() {
        return -1;
    }
    let name = match cstr_to_str(ticket) {
        Some(s) => s.to_string(),
        None => return -1,
    };
    let schema = (*table).schema.clone();
    let batches = (*table).batches.clone();
    let mut store = (*h).store.lock().unwrap();
    store.insert(name, (schema, batches));
    0
}

/// Remove a ticket from the server. Returns 0 ok (even if missing), -1 bad arg.
#[no_mangle]
pub unsafe extern "C" fn ar_flight_server_remove(
    h: *const FlightServerHandle,
    ticket: *const c_char,
) -> c_int {
    if h.is_null() || ticket.is_null() {
        return -1;
    }
    let name = match cstr_to_str(ticket) {
        Some(s) => s.to_string(),
        None => return -1,
    };
    let mut store = (*h).store.lock().unwrap();
    store.remove(&name);
    0
}

/// Stop the server and release its handle.
#[no_mangle]
pub unsafe extern "C" fn ar_flight_server_stop(h: *mut FlightServerHandle) {
    if h.is_null() {
        return;
    }
    let mut hb = Box::from_raw(h);
    if let Some(tx) = hb.shutdown.take() {
        let _ = tx.send(());
    }
    drop(hb);
}

// ── Flight client ──────────────────────────────────────────────────

pub struct FlightClientHandle {
    inner: FlightServiceClient<Channel>,
}

/// Connect to a Flight endpoint. `addr` must be a gRPC URL such as
/// "http://127.0.0.1:50051". NULL on failure.
#[no_mangle]
pub unsafe extern "C" fn ar_flight_client_connect(
    addr: *const c_char,
) -> *mut FlightClientHandle {
    let a = match cstr_to_str(addr) {
        Some(s) => s.to_string(),
        None => return ptr::null_mut(),
    };
    let rt = flight_rt();
    let chan = match rt.block_on(async {
        Channel::from_shared(a).map_err(|e| e.to_string())?
            .connect()
            .await
            .map_err(|e| e.to_string())
    }) {
        Ok(c) => c,
        Err(_) => return ptr::null_mut(),
    };
    let cli = FlightServiceClient::new(chan);
    box_into_raw(FlightClientHandle { inner: cli })
}

/// `do_get` — pull a Table by ticket name. NULL on failure.
#[no_mangle]
pub unsafe extern "C" fn ar_flight_client_do_get(
    h: *mut FlightClientHandle,
    ticket: *const c_char,
) -> *mut TableHandle {
    if h.is_null() || ticket.is_null() {
        return ptr::null_mut();
    }
    let name = match cstr_to_str(ticket) {
        Some(s) => s.to_string(),
        None => return ptr::null_mut(),
    };
    let rt = flight_rt();
    let res = rt.block_on(async {
        let mut cli = (*h).inner.clone();
        let req = Ticket { ticket: name.into_bytes().into() };
        let mut stream = cli.do_get(req).await.map_err(|e| e.to_string())?.into_inner();
        // First message must carry the schema.
        let first = stream
            .next()
            .await
            .ok_or_else(|| "empty do_get stream".to_string())?
            .map_err(|e| e.to_string())?;
        let schema = Arc::new(
            Schema::try_from(&first).map_err(|e| e.to_string())?,
        );
        let mut batches: Vec<RecordBatch> = Vec::new();
        let dict_tracker: StdHashMap<i64, ArrayRef> = StdHashMap::new();
        while let Some(msg) = stream.next().await {
            let fd = msg.map_err(|e| e.to_string())?;
            // header_type == 1 (Schema) → skip; 3 (RecordBatch) → decode
            // arrow-flight 53 handles dispatch inside flight_data_to_arrow_batch
            // by ignoring non-batch messages (returns error for non-batches),
            // so we have to detect schema messages ourselves by checking
            // whether the data buffer is empty (schema-only messages have no
            // body data). Easier: rely on `data_body` length.
            if fd.data_body.is_empty() && fd.data_header.len() > 0 {
                continue;
            }
            let batch = flight_data_to_arrow_batch(&fd, schema.clone(), &dict_tracker)
                .map_err(|e| e.to_string())?;
            batches.push(batch);
        }
        Ok::<_, String>((schema, batches))
    });
    match res {
        Ok((schema, batches)) => box_into_raw(TableHandle { schema, batches }),
        Err(_) => ptr::null_mut(),
    }
}

/// `do_put` — upload `table` to the server under ticket name `ticket`.
/// Returns 0 ok, -1 bad arg, -2 stream error.
#[no_mangle]
pub unsafe extern "C" fn ar_flight_client_do_put(
    h: *mut FlightClientHandle,
    ticket: *const c_char,
    table: *const TableHandle,
) -> c_int {
    if h.is_null() || ticket.is_null() || table.is_null() {
        return -1;
    }
    let name = match cstr_to_str(ticket) {
        Some(s) => s.to_string(),
        None => return -1,
    };
    let schema = (*table).schema.clone();
    let batches: Vec<RecordBatch> = (*table).batches.clone();
    let rt = flight_rt();
    let res = rt.block_on(async {
        let mut cli = (*h).inner.clone();
        let mut data = batches_to_flight_data(schema.as_ref(), batches)
            .map_err(|e| e.to_string())?;
        // Attach the descriptor to the first (schema) message so the server
        // knows under what name to file this stream.
        if let Some(first) = data.first_mut() {
            first.flight_descriptor = Some(FlightDescriptor::new_path(vec![name]));
        }
        let req = tonic::Request::new(stream::iter(data));
        let mut resp = cli.do_put(req).await.map_err(|e| e.to_string())?.into_inner();
        // Drain any PutResult messages.
        while let Some(msg) = resp.next().await {
            let _ = msg.map_err(|e| e.to_string())?;
        }
        Ok::<_, String>(())
    });
    match res {
        Ok(_) => 0,
        Err(_) => -2,
    }
}

/// `list_flights` — return a JSON array of ticket names with row counts.
/// Caller frees the returned string with `ar_free_string`.
#[no_mangle]
pub unsafe extern "C" fn ar_flight_client_list_flights(
    h: *mut FlightClientHandle,
) -> *mut c_char {
    if h.is_null() {
        return ptr::null_mut();
    }
    let rt = flight_rt();
    let res = rt.block_on(async {
        let mut cli = (*h).inner.clone();
        let mut s = cli
            .list_flights(Criteria { expression: Default::default() })
            .await
            .map_err(|e| e.to_string())?
            .into_inner();
        let mut out: Vec<(String, i64)> = Vec::new();
        while let Some(msg) = s.next().await {
            let info = msg.map_err(|e| e.to_string())?;
            let name = info
                .flight_descriptor
                .as_ref()
                .and_then(|d| d.path.get(0).cloned())
                .unwrap_or_default();
            out.push((name, info.total_records));
        }
        Ok::<_, String>(out)
    });
    let list = match res {
        Ok(v) => v,
        Err(_) => return ptr::null_mut(),
    };
    let mut s = String::from("[");
    for (i, (name, rows)) in list.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let escaped = name.replace('\\', "\\\\").replace('"', "\\\"");
        s.push_str(&format!("{{\"ticket\":\"{}\",\"rows\":{}}}", escaped, rows));
    }
    s.push(']');
    ret_cstr(s)
}

/// Release a client handle (drops the underlying gRPC channel).
#[no_mangle]
pub unsafe extern "C" fn ar_flight_client_close(h: *mut FlightClientHandle) {
    if h.is_null() {
        return;
    }
    drop(Box::from_raw(h));
}
