# Working with Dates and Times

GFQL predicates support filtering by datetime, date, and time values. This guide covers common patterns and gotchas when working with temporal data.

## Required Imports

```python
# Core imports
import graphistry
from graphistry import n, e_forward, e_reverse, e_undirected

# Temporal predicates
from graphistry.compute import (
    gt, lt, ge, le, eq, ne, between, is_in,
    DateTimeValue, DateValue, TimeValue
)

# Standard datetime types
import pandas as pd
from datetime import datetime, date, time, timedelta
```

## Supported Types and Standards

### Supported Python Types

- [`pd.Timestamp`](https://pandas.pydata.org/docs/reference/api/pandas.Timestamp.html) - Pandas timestamp
- [`datetime`](https://docs.python.org/3/library/datetime.html#datetime.datetime) - Python datetime
- [`date`](https://docs.python.org/3/library/datetime.html#datetime.date) - Date only (no time)
- [`time`](https://docs.python.org/3/library/datetime.html#datetime.time) - Time only (no date)
- Wire protocol dicts - For ISO strings and JSON compatibility

<!-- doc-test: xfail -->
```python
# Use datetime objects
gt(pd.Timestamp("2023-01-01 12:00:00"))
between(datetime(2023, 1, 1), datetime(2023, 12, 31))

# Wire protocol dicts accept ISO strings
gt({"type": "datetime", "value": "2023-01-01T00:00:00", "timezone": "UTC"})

# Raw strings raise ValueError
gt("2023-01-01")  # ValueError
```

### Creating from Strings

```python
# Timestamps
pd.Timestamp("2023-01-01T12:00:00Z")  # UTC
pd.Timestamp("2023-01-01 12:00:00")   # Naive

# Date/Time objects
date.fromisoformat("2023-01-01")      # date(2023, 1, 1)
time.fromisoformat("14:30:00")        # time(14, 30, 0)
```

### Standards
- [ISO 8601](https://en.wikipedia.org/wiki/ISO_8601) datetime strings: `"2023-01-01T12:00:00Z"`
- [IANA timezone](https://www.iana.org/time-zones) names: `"US/Eastern"`, `"UTC"`

### Wire Protocol Types
For JSON serialization and cross-system compatibility:
- **DateTimeWire**: `{"type": "datetime", "value": "ISO-8601-string", "timezone": "IANA-timezone"}`
- **DateWire**: `{"type": "date", "value": "YYYY-MM-DD"}`
- **TimeWire**: `{"type": "time", "value": "HH:MM:SS[.ffffff]"}`

Note: The `timezone` field is optional for DateTimeWire and defaults to "UTC" if omitted.

## Basic Usage

### Datetime Filtering

Filter nodes or edges based on datetime values:

```python
import pandas as pd
from datetime import datetime
from graphistry import n, e_forward
from graphistry.compute import gt, lt, between

# Filter nodes created after a specific datetime
recent_nodes = g.gfql([
    n(filter_dict={"created_at": gt(pd.Timestamp("2023-01-01 12:00:00"))})
])

# Filter edges within a date range
date_range_edges = g.gfql([
    n(), e_forward(edge_match={"timestamp": between(
        datetime(2023, 1, 1),
        datetime(2023, 12, 31)
    )}), n()
])
```

### Comparison Operators (Python, Row Expressions, Wire)

Temporal comparisons use the same core operators across APIs:

- Python predicate helpers: `gt`, `ge`, `lt`, `le`, `eq`, `ne`
- Wire protocol predicate types: `GT`, `GE`, `LT`, `LE`, `EQ`, `NE`
- `where_rows(expr="...")` comparators: `=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`

Example mapping:

- Python: `gt(pd.Timestamp("2024-01-01"))`
- Wire: `{"type": "GT", "val": {"type": "datetime", "value": "2024-01-01T00:00:00", "timezone": "UTC"}}`
- Row expression: `where_rows(expr="created_at > created_cutoff")`

### WHERE Context (What Works Where)

Temporal filters work in different forms depending on GFQL context:

| Context | Temporal form | Notes |
| --- | --- | --- |
| Matcher filters (`n(filter_dict=...)`, `e_forward(edge_match=...)`) | Predicate helpers (`gt`, `ge`, `lt`, `le`, `eq`, `ne`, `between`, `is_in`) | Primary place for temporal predicates |
| Same-path `where=[...]` | `compare(col(...), op, col(...))` with `op` in `==`, `!=`, `<`, `<=`, `>`, `>=` | Alias-column comparisons; predicate helpers are not used here |
| Row pipeline `where_rows(filter_dict=...)` | Same predicate helpers as matcher filters | Useful after `rows(...)` in `MATCH ... RETURN` flows |
| Row pipeline `where_rows(expr="...")` | Expression comparators `=`, `!=`, `<>`, `<`, `<=`, `>`, `>=` | Expression parser syntax; no predicate helper function calls inside `expr` |

See also:
- {doc}`GFQL WHERE (Same-Path Constraints) <where>`
- {doc}`GFQL RETURN (Row Pipelines) <return>`

### Temporal WHERE Examples (Valid vs Invalid)

```python
import pandas as pd
from datetime import datetime

from graphistry import n, e_forward, col, compare
from graphistry.compute import rows, where_rows, return_, lt

# 1) Same-path WHERE (MATCH-stage): use compare(..., op, ...)
g.gfql(
    [
        n({"type": "event"}, name="a"),
        e_forward(name="e"),
        n({"type": "event"}, name="b"),
    ],
    where=[compare(col("a", "created_at"), "<", col("b", "created_at"))],
)

# 2) Row-pipeline WHERE with predicate helpers: where_rows(filter_dict=...)
g.gfql([
    n({"type": "event"}, name="evt"),
    rows(table="nodes", source="evt"),
    where_rows(filter_dict={"created_at": lt(pd.Timestamp("2024-01-01T00:00:00Z"))}),
    return_(["id", "created_at"]),
])

# 3) Row-pipeline WHERE with expression comparators: where_rows(expr="...")
g.gfql([
    n({"type": "event"}, name="evt"),
    rows(table="nodes", source="evt"),
    where_rows(expr="created_at < cutoff_ts"),
    return_(["id", "created_at", "cutoff_ts"]),
])

# INVALID for same-path WHERE:
# where=[lt(col("a", "created_at"))]  # predicate helper form is not valid here
```

### Date-Only Filtering

For date comparisons (ignoring time):

```python
from datetime import date
from graphistry.compute import eq, ge

# Filter nodes by exact date
specific_date = g.gfql([
    n(filter_dict={"event_date": eq(date(2023, 6, 15))})
])

# Filter nodes on or after a date
after_date = g.gfql([
    n(filter_dict={"start_date": ge(date(2023, 1, 1))})
])
```

### Time-Only Filtering

Filter based on time of day:

```python
from datetime import time
from graphistry.compute import is_in, between

# Filter events at specific times
morning_events = g.gfql([
    n(filter_dict={"event_time": is_in([
        time(9, 0, 0),
        time(9, 30, 0),
        time(10, 0, 0)
    ])})
])

# Filter events in time range
business_hours = g.gfql([
    n(filter_dict={"timestamp": between(
        time(9, 0, 0),
        time(17, 0, 0)
    )})
])
```

## Timezone Support

### Two events at 01:30

On 3 November 2024 in New York the clock went back an hour. Event 1
occurred at 01:30 with offset −04:00 and event 2 at 01:30 with offset
−05:00. Event 3 has no timestamp. To select just one event, compare
instants. To find both occurrences of a clock reading, first convert to
the intended zone and then remove the zone.

```python
import json
import pandas as pd
import graphistry
from graphistry import eq, is_in, n
from graphistry.compute.chain import Chain

utc = pd.to_datetime(["2024-11-03 05:30", "2024-11-03 06:30", None], utc=True)
events = pd.DataFrame({"id": [1, 2, 3], "stamp": utc.tz_convert("America/New_York")})
events["local"] = events["stamp"].dt.tz_localize(None)
edges = pd.DataFrame({"s": [1, 2], "d": [2, 3]})
graph = graphistry.nodes(events, "id").edges(edges, "s", "d")

def selected(column, predicate):
    query = Chain([n(filter_dict={column: predicate})])
    restored = Chain.from_json(json.loads(json.dumps(query.to_json())))
    return [sorted(graph.gfql(q, engine="pandas")._nodes["id"]) for q in (query, restored)]

clock = pd.Timestamp("2024-11-03 01:30")
assert selected("local", eq(clock)) == [[1, 2], [1, 2]]
assert selected("stamp", eq(utc[0])) == [[1], [1]]
assert selected("stamp", is_in([utc[1]])) == [[2], [2]]
```

Each pair gives IDs before and after JSON. With pandas 3.0.6 and Polars
2.2.0 on CPU, the three examples agree. The missing event matches none
of them. On PyGraphistry revision `18dd410`, `is_in([clock])` on
`local` instead gives IDs 1 and 2 before JSON and no IDs afterwards.
The writer labels the naive value UTC. See
[the membership issue](https://github.com/graphistry/pygraphistry/issues/3081)
before relying on a local timestamp surviving a round trip.

`tz_convert` preserves the instant. Assigning a zone with `tz_localize`
interprets a wall time and needs an ambiguity choice for this hour.
Dropping the zone loses the distinction. A missing value has no clock
reading at all. In Arrow the validity bitmap records that separately
from the column's timezone. For the same three values, Arrow equality
against the first instant yields `[True, False, None]` while
`is_in` with that instant yields `[True, False, False]`. Negating those
masks gives different results for event 3.

### Choosing a representation

| Meaning | Python predicate input | Cypher constructor | Dataframe and Arrow representation |
| --- | --- | --- | --- |
| Calendar day | `date` or `DateValue` | `date()` | Polars Date, Arrow date32 |
| Clock reading | `time` or `TimeValue` | `localtime()`, `time()` | Polars Time, Arrow time64. Store an offset separately if needed. |
| Local date and time | Naive `datetime` or `pd.Timestamp` | `localdatetime()` | Naive pandas or Polars datetime, Arrow timestamp without a zone |
| Instant | Aware `datetime` or `pd.Timestamp` | `datetime()` with an offset | Zoned pandas or Polars datetime, Arrow timestamp with a zone |
| Elapsed time | Compute bounds with `timedelta` | `duration()` in supported expressions | pandas timedelta, Polars or Arrow duration for fixed units |

These are storage choices. A column has one timezone, so preserve original
per-row offsets separately if needed. Python datetime has microsecond
precision. Check the column unit before converting nanosecond values to
Python objects. Calendar months have no fixed duration.

### What crosses the wire

- A tagged ISO datetime without a `timezone` field defaults to UTC.
  A string without an offset takes the specified zone. With an offset,
  the reader converts the instant to the specified zone.
- An explicit `"timezone": null` for local time is a **proposal**.
  The reader at `18dd410` rejects it before execution. Check the
  [reader compatibility examples](https://github.com/graphistry/pygraphistry/issues/3454)
  before sending a query to a different version. Changing the server's
  result format cannot recover information lost in the request.
- For [numeric epochs](wire_protocol_examples.md), specify seconds or
  milliseconds. Use ISO strings for finer precision and verify adjacent
  values on the target reader. Avoid rounding nanosecond counts through a
  JavaScript number.
- Equality and membership can follow different execution paths.
  [Cypher CPU results](https://github.com/graphistry/pygraphistry/issues/3453)
  include a schema error for local membership against a zoned column and
  unsupported Polars row expressions. Check support for the expression
  and engine you use. The CPU example above makes no claim about a GPU
  backend or a deployed server.

## Advanced Usage

### Mixed Temporal and Non-Temporal Predicates

Combine temporal predicates with other filters:

```python
from graphistry.compute import gt, lt, eq

# Complex filter with multiple conditions
complex_filter = g.gfql([
    n(filter_dict={
        "created_at": gt(datetime(2023, 1, 1)),
        "status": eq("active"),
        "priority": gt(5)
    })
])
```

### Using Wire Protocol Dictionaries Directly

You can pass wire protocol dictionaries directly to predicates, which is useful for programmatic predicate creation or when working with JSON configurations:

```python
# Pass wire protocol dictionaries directly
filter_with_dict = g.gfql([
    n(filter_dict={"timestamp": gt({
        "type": "datetime",
        "value": "2023-01-01T12:00:00",
        "timezone": "UTC"
    })})
])

# Works with all temporal predicates
date_range_filter = g.gfql([
    n(filter_dict={"event_date": between(
        {"type": "date", "value": "2023-01-01"},
        {"type": "date", "value": "2023-12-31"}
    )})
])

# And with is_in for multiple values
time_filter = g.gfql([
    n(filter_dict={"event_time": is_in([
        {"type": "time", "value": "09:00:00"},
        {"type": "time", "value": "12:00:00"},
        {"type": "time", "value": "17:00:00"}
    ])})
])
```

This is the same format used by the wire protocol, making it easy to:
- Store predicate configurations in JSON files
- Build predicates programmatically from external data sources
- Share predicate definitions between Python and other systems

### Temporal Predicates in Multi-Hop Queries

Use temporal filters in complex graph traversals:

```python
# Find all transactions after a date, then their related accounts
recent_transactions = g.gfql([
    n(filter_dict={"type": eq("transaction"),
                   "date": gt(date(2023, 6, 1))}),
    e_forward(edge_match={"relationship": eq("involves")}),
    n(filter_dict={"type": eq("account")})
])
```

## Temporal Value Classes

PyGraphistry provides three temporal value classes for precise control:

### DateTimeValue

For full datetime with optional timezone:

```python
from graphistry.compute import DateTimeValue, gt

# Create datetime value with timezone
dt_value = DateTimeValue("2023-01-01T12:00:00", "US/Eastern")

# Use in predicate
filter_dt = g.gfql([
    n(filter_dict={"timestamp": gt(dt_value)})
])
```

### DateValue

For date-only comparisons:

```python
from graphistry.compute import DateValue, between

# Create date values
start = DateValue("2023-01-01")
end = DateValue("2023-12-31")

# Use in between predicate
year_filter = g.gfql([
    n(filter_dict={"event_date": between(start, end)})
])
```

### TimeValue

For time-of-day comparisons:

```python
from graphistry.compute import TimeValue, is_in

# Create time values
morning = TimeValue("09:00:00")
noon = TimeValue("12:00:00")

# Filter by specific times
time_filter = g.gfql([
    n(filter_dict={"daily_event": is_in([morning, noon])})
])
```

## Best Practices

1. **Use Explicit Types**: Always use `pd.Timestamp`, `datetime`, `date`, or `time` objects instead of strings to avoid ambiguity.

2. **Timezone Awareness**: When working with timestamps across timezones, always specify timezones explicitly.

3. **Performance**: Temporal comparisons are optimized for pandas DataFrames. For large datasets, ensure your datetime columns are properly typed.

4. **JSON Serialization**: Check the IDs before and after JSON, especially for naive timestamps in membership filters.

## Duration and interval queries

Python temporal predicate dictionaries support dates, times and datetimes. The Cypher frontend supports a subset of duration expressions. For a portable predicate, compute the timestamp bounds first.

```python
# Instead of duration literals, calculate explicit timestamps
from datetime import datetime, timedelta

# Find events within last 7 days
now = datetime.now()
week_ago = now - timedelta(days=7)
recent_events = g.gfql([
    n(filter_dict={"timestamp": gt(pd.Timestamp(week_ago))})
])

# For recurring intervals, use multiple conditions
business_days = g.gfql([
    n(filter_dict={
        "timestamp": between(
            pd.Timestamp("2023-01-01"),
            pd.Timestamp("2023-12-31")
        )
    })
])
```

## Common Patterns

### Filter Recent Data

```python
from datetime import datetime, timedelta

# Get data from last 30 days
thirty_days_ago = datetime.now() - timedelta(days=30)
recent_data = g.gfql([
    n(filter_dict={"timestamp": gt(pd.Timestamp(thirty_days_ago))})
])
```

### Business Hours Filtering

```python
# Filter events during business hours
business_hours = g.gfql([
    n(filter_dict={
        "timestamp": between(time(9, 0, 0), time(17, 0, 0))
    })
])
```

### Quarterly Data Analysis

```python
# Q1 2023 data
q1_2023 = g.gfql([
    n(filter_dict={
        "date": between(
            date(2023, 1, 1),
            date(2023, 3, 31)
        )
    })
])
```

## Error Handling

<!-- doc-test: xfail -->
```python
# Strings raise ValueError - always use datetime objects
gt("2023-01-01")                # ValueError: Raw string not allowed
gt(pd.Timestamp("2023-01-01"))  # Correct: Use pandas Timestamp
```

## See Also

- [GFQL Predicates API Reference](../api/gfql/predicates.rst)
- [GFQL Chain Operations](../api/gfql/chain.rst)
- [Wire Protocol Reference](wire_protocol_examples.md)
