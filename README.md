# chuks_arrow — User Manual

Apache Arrow for Chuks, powered by the [arrow-rs](https://crates.io/crates/arrow)
Rust crate. Build typed columnar arrays, batches and tables; run a full compute
kernel surface (filter, take, cast, sort, compare, arithmetic, boolean, string,
aggregates, group-by, hash-join); read and write **Parquet**, **Arrow IPC /
Feather** (LZ4 + ZSTD); move data zero-copy over the **Arrow C Data Interface**
and **Arrow Flight** RPC, all at native speed.

---

## Install

```bash
chuks add @chuks/arrow
```

---

## Quick start

```chuks
import { Arrow, DataType, Field, Schema, Builder, Array, RecordBatch } from "pkg/@chuks/arrow"

const ar = new Arrow()                                  // builds/loads the cached shim

// Build two typed columns.
const idb: Builder = ar.builder(DataType.INT64, 3)
idb.appendInts([1, 2, 3])
const ids: Array = idb.finish()

const pb: Builder = ar.builder(DataType.FLOAT64, 3)
pb.appendFloats([9.99, 19.5, 4.0])
const price: Array = pb.finish()

// Assemble a RecordBatch.
const schema: Schema = ar.schema([
    ar.field("id", DataType.INT64, false, ""),
    ar.field("price", DataType.FLOAT64, false, ""),
], "")
const batch: RecordBatch = ar.batch(schema, [ids, price])

println("rows=" + string(batch.numRows()) + " cols=" + string(batch.numColumns()))
println("total=" + string(ar.sum(price)))               // aggregate kernel

batch.close(); price.close(); ids.close()
```

> **Memory.** Every `Array`, `Builder`, `RecordBatch`, `Table`, `Schema` and
> `Field` owns Rust-side state. Call `.close()` when done (safe to call twice).
> Inside the [Jupyter kernel](https://chuks.org/ai-data/jupyter) each cell is its
> own process, so closing is cosmetic.

`new Arrow(shimDir?)` builds (or loads the cached) Rust shim. `shimDir` defaults
to `chuks_packages/@chuks/arrow`; pass an explicit path only when developing the
shim locally.

---

## Type codes (`DataType`)

Column types are Arrow C Data Interface format strings, exposed as constants:

| Constant           | Code  | Constant                | Code  |
| ------------------ | ----- | ----------------------- | ----- |
| `DataType.INT8`    | `"c"` | `DataType.UINT8`        | `"C"` |
| `DataType.INT16`   | `"s"` | `DataType.UINT16`       | `"S"` |
| `DataType.INT32`   | `"i"` | `DataType.UINT32`       | `"I"` |
| `DataType.INT64`   | `"l"` | `DataType.UINT64`       | `"L"` |
| `DataType.FLOAT32` | `"f"` | `DataType.FLOAT64`      | `"g"` |
| `DataType.BOOL`    | `"b"` | `DataType.NULL`         | `"n"` |
| `DataType.UTF8`    | `"u"` | `DataType.LARGE_UTF8`   | `"U"` |
| `DataType.BINARY`  | `"z"` | `DataType.LARGE_BINARY` | `"Z"` |

---

## Building arrays (`Builder`)

`ar.builder(typeCode, capacity)` returns a typed builder.

| Method                       | Description                                                   |
| ---------------------------- | ------------------------------------------------------------- |
| `b.appendInt(v)`             | Append one integer (Int/UInt columns).                        |
| `b.appendInts(values)`       | Bulk-append a `[]int` (one FFI call). Returns count.          |
| `b.appendFloat(v)`           | Append one float (Float32/64).                                |
| `b.appendFloats(values)`     | Bulk-append a `[]float`. Returns count.                       |
| `b.appendFloat32Buf(buf, n)` | Bulk-append `n` values from a raw f32 `CPtr` (no f64 detour). |
| `b.appendString(v)`          | Append one string (Utf8/LargeUtf8).                           |
| `b.appendStrings(values)`    | Bulk-append a `[]string`.                                     |
| `b.appendBool(v)`            | Append one bool.                                              |
| `b.appendBytes(bytes)`       | Append a binary cell from a `[]int` of byte values (0..255).  |
| `b.appendDecimal(v)`         | Append a decimal from its string form.                        |
| `b.appendNull()`             | Append a null (respects the column's null bitmap).            |
| `b.len()`                    | Number of values appended so far.                             |
| `b.finish()`                 | Consume the builder and return an `Array`.                    |

---

## Reading arrays (`Array`)

| Method             | Returns  | Description                                                                                                                                       |
| ------------------ | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `a.len()`          | `int`    | Number of elements.                                                                                                                               |
| `a.nullCount()`    | `int`    | Number of nulls.                                                                                                                                  |
| `a.typeCode()`     | `string` | The column's `DataType` code.                                                                                                                     |
| `a.isNull(i)`      | `bool`   | Whether element `i` is null.                                                                                                                      |
| `a.getInt(i)`      | `int`    | Element `i` as an int.                                                                                                                            |
| `a.getFloat(i)`    | `float`  | Element `i` as a float.                                                                                                                           |
| `a.getString(i)`   | `string` | Element `i` as a string.                                                                                                                          |
| `a.getBool(i)`     | `bool`   | Element `i` as a bool.                                                                                                                            |
| `a.getBytes(i)`    | `[]int`  | Binary cell `i` as byte values.                                                                                                                   |
| `a.getDecimal(i)`  | `string` | Decimal cell `i` in string form.                                                                                                                  |
| `a.valuesF32Ptr()` | `CPtr`   | Raw pointer to a **Float32** array's contiguous buffer (zero-copy; valid while the array is alive). Null for non-f32 arrays. Pair with `a.len()`. |

The `valuesF32Ptr()` / `appendFloat32Buf()` pair is the **zero-copy f32 bridge**:
an f32 column's buffer can be handed straight to a consumer (e.g. an ONNX model
via `chuks_onnx`) without copying.

---

## RecordBatch & Table

`ar.batch(schema, arrays)` builds a `RecordBatch`; `ar.table(schema, batches)`
concatenates batches with a shared schema.

| RecordBatch      | Table            |
| ---------------- | ---------------- |
| `b.numRows()`    | `t.numRows()`    |
| `b.numColumns()` | `t.numColumns()` |
| `b.schema()`     | `t.numBatches()` |
| `b.column(i)`    | `t.schema()`     |
|                  | `t.batch(i)`     |

`Field` / `Schema` are created with `ar.field(name, typeCode, nullable,
metadataKv)` and `ar.schema(fields, metadataKv)`, where `metadataKv` is a
`"k=v,k2=v2"` string (empty for none).

---

## Compute kernels

All kernels are methods on the `Arrow` handle and return new `Array`s / batches.

| Group       | Methods                                                                                                       |
| ----------- | ------------------------------------------------------------------------------------------------------------- |
| Select      | `filter(a, mask)`, `filterBatch(b, mask)`, `take(a, idx)`, `takeBatch(b, idx)`                                |
| Cast / sort | `cast(a, toType)`, `sort(a, desc?, nullsFirst?)`, `sortIndices(a, …)`, `sortBatch(b, colIdx, …)`              |
| Compare     | `eq`, `neq`, `lt`, `lte`, `gt`, `gte` `(a, b) -> bool mask`                                                   |
| Arithmetic  | `add`, `sub`, `mul`, `div` `(a, b)`                                                                           |
| Boolean     | `and_(a, b)`, `or_(a, b)`, `not_(a)`                                                                          |
| String      | `strLength(a)`, `strContains(a, s)`, `strStartsWith(a, s)`, `strEndsWith(a, s)`, `strLower(a)`, `strUpper(a)` |

```chuks
const over = ar.gt(price, threshold)        // bool mask
const dear = ar.filter(price, over)         // rows where price > threshold
const bumped = ar.mul(price, factor)        // elementwise price * factor
```

### Aggregates, group-by, join

| Method                                  | Description                                                               |
| --------------------------------------- | ------------------------------------------------------------------------- |
| `ar.sum(a)` / `mean(a)`                 | `float` reductions.                                                       |
| `ar.min(a)` / `max(a)`                  | Result as a JSON-encoded `string` (any type).                             |
| `ar.count(a)`                           | Non-null count (`int`).                                                   |
| `ar.agg(a, op)` / `aggFloat` / `aggInt` | Generic reduction; `op` is `Agg.SUM/MIN/MAX/MEAN/COUNT`.                  |
| `ar.groupBy(batch, keyCol, valCol, op)` | Fast group-by → `RecordBatch` (keys + aggregated values).                 |
| `ar.hashJoin(left, right, …)`           | Hash join two batches on key columns (`JoinKind.INNER/LEFT/RIGHT/OUTER`). |

---

## I/O — Parquet, IPC, Feather

| Method                                                             | Description                                                                                |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------ |
| `ar.writeParquet(path, table, compression?)`                       | Write Parquet. `compression`: `snappy` (default), `gzip`, `lz4`, `zstd`, `brotli`, `none`. |
| `ar.readParquet(path)`                                             | Read a Parquet file into a `Table`.                                                        |
| `ar.readParquetLimited(path, maxRowGroups)`                        | Read only the first `maxRowGroups` row groups.                                             |
| `ar.parquetMetadata(path)`                                         | Parquet metadata as a JSON string.                                                         |
| `ar.writeIpc(path, table, compression?)` / `readIpc(path)`         | Arrow IPC stream (`""`, `lz4`, `zstd`).                                                    |
| `ar.writeFeather(path, table, compression?)` / `readFeather(path)` | Feather v2.                                                                                |

```chuks
ar.writeParquet("./out.parquet", table, "zstd")
const t = ar.readParquet("./out.parquet")
```

---

## Zero-copy interchange — C Data Interface

Move an array to/from another Arrow-speaking library (DuckDB, Polars, an FFI
consumer) with **no data copy**, via the Arrow C Data Interface:

```chuks
import { ArrowSchema, ArrowArray } from "std/chuksArrow"

const outSch: ArrowSchema = new ArrowSchema()
const outArr: ArrowArray = new ArrowArray()
ar.exportArray(myArray, outSch, outArr)         // hand outSch/outArr to the consumer
// …consumer reads the buffers in place…
const back: Array = ar.importArray(outSch, outArr)   // import a foreign array
```

---

## Arrow Flight (gRPC)

A Flight server/client for moving `Table`s over the network.

| Server                                   | Client                                                 |
| ---------------------------------------- | ------------------------------------------------------ |
| `ar.flightServerStart(addr)`             | `ar.flightClientConnect(addr)`                         |
| `ar.flightServerPut(srv, ticket, table)` | `ar.flightClientDoGet(client, ticket)`                 |
| `ar.flightServerRemove(srv, ticket)`     | `ar.flightClientDoPut(client, ticket, table)`          |
| `ar.flightServerAddr(srv)` / `Stop(srv)` | `ar.flightClientListFlights(client)` / `Close(client)` |

---

## Nested types

Constructors and accessors for `List` / `LargeList` / `FixedSizeList`, `Struct`,
`Dictionary`, `Map`, and `Union`:

`ar.listArray(child, offsets, large)`, `ar.fixedSizeListArray(child, size)`,
`ar.listChild(a)`, `ar.structArray(names, children)`, `ar.structField(a, i)`,
`ar.structFieldByName(a, name)`, `ar.dictionaryArray(indices, values)`,
`ar.mapArray(keys, values, offsets, …)`, `ar.unionSparse(names, children, …)`,
plus their `*NumFields` / `*FieldName` / `*Keys` / `*Values` accessors.

---

## Performance notes

- Bulk builders (`appendInts` / `appendFloats` / `appendFloat32Buf` /
  `appendStrings`) are single FFI calls with one Rust-side memcpy — prefer them
  over per-element `appendInt` in hot loops.
- Compute kernels run in native arrow-rs; at-or-better-than pyarrow throughput on
  every kernel except hash-join.
- `valuesF32Ptr()` and the C Data Interface are the zero-copy paths — no bytes
  are copied when sharing buffers across libraries.

## Limitations

- `valuesF32Ptr()` is a borrow: keep the source `Array` alive while the pointer
  is in use.
- Hash-join is the one kernel not yet at pyarrow parity on throughput.

## See also

- [chuks_onnx](https://github.com/chuks-lang/chuks_onnx) — ONNX inference; consumes
  f32 buffers zero-copy via `valuesF32Ptr()`.
- [chuks_polars](https://github.com/chuks-lang/chuks_polars) — DataFrame analytics.
- [Apache Arrow](https://arrow.apache.org) — the columnar standard.
