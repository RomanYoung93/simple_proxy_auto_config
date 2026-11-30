# simple_proxy_auto_config

Parse a PAC file and evaluate its JavaScript logic in a minimal evaluator to determine the proxy for a given URL.

```python
from simple_proxy_auto_config import find_proxy

pac = '''
function FindProxyForURL(url, host) {
    if (shExpMatch(host, "*.internal.example")) {
        return "DIRECT";
    }
    return "PROXY proxy.example:8080; DIRECT";
}
'''

print(find_proxy(pac, "http://intranet.internal.example/"))
# DIRECT
print(find_proxy(pac, "http://public.example/"))
# PROXY proxy.example:8080; DIRECT
```

## Why this exists

A PAC file is JavaScript, but almost every PAC file in the wild uses only a
narrow, expression-oriented subset of the language. Pulling in a full
JavaScript engine to evaluate it means a large third-party dependency, and in
restricted environments that dependency may not be installable at all.

This library takes the opposite trade-off: it implements a small parser and
tree-walking interpreter for exactly the constructs that PAC files need, and
ships with the standard PAC helper functions. The cost is that loops,
`switch`, exceptions, regular expressions, and user-defined closures beyond
simple function declarations are not supported. A PAC file that relies on
them will raise `PacError` rather than silently returning the wrong proxy.

## API

`find_proxy(pac_source: str, url: str) -> str` parses `pac_source`, evaluates
`FindProxyForURL(url, host)`, and returns the resulting string. The host is
extracted from `url` by stripping the scheme, userinfo, port, path, query, and
fragment. An IPv6 host is returned without its brackets.

`PacError` is raised for parse errors, evaluation errors, and a missing
`FindProxyForURL` function.

## The awkward edge

Unknown helper functions are not errors on their own: an identifier that this
evaluator does not know resolves to `undefined`, so a guard such as
`if (someBrowserHelper(host))` does not crash the whole evaluation. But
*calling* that unknown value does raise `PacError`, because there is nothing to
call. If a PAC file depends on a browser-specific helper, rewrite the PAC file
to avoid it or provide the helper yourself before evaluating.

Date- and DNS-dependent helpers (`dnsResolve`, `isResolvable`, `weekdayRange`,
`dateRange`, `timeRange`) are present but return fixed values, because this
evaluator deliberately has no network or clock access. `myIpAddress` returns
`127.0.0.1`.
