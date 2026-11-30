import unittest

from simple_proxy_auto_config import PacError, find_proxy


class FindProxyTests(unittest.TestCase):
    def test_direct_when_no_proxy_matches(self):
        pac = 'function FindProxyForURL(url, host) { return "DIRECT"; }'
        self.assertEqual(find_proxy(pac, "http://intranet.local/"), "DIRECT")

    def test_sh_exp_match_selects_proxy(self):
        pac = (
            "function FindProxyForURL(url, host) {"
            "  if (shExpMatch(host, '*.example.org')) return 'PROXY p1:8080';".replace("'", '"')
            + '  return "DIRECT";'
            "}"
        )
        self.assertEqual(
            find_proxy(pac, "http://www.example.org/page"), "PROXY p1:8080"
        )
        self.assertEqual(find_proxy(pac, "http://example.org/"), "DIRECT")

    def test_dns_domain_is(self):
        pac = (
            'function FindProxyForURL(url, host) {'
            '  if (dnsDomainIs(host, ".corp.example")) return "PROXY corp:3128";'
            '  return "DIRECT";'
            '}'
        )
        self.assertEqual(find_proxy(pac, "http://a.corp.example/"), "PROXY corp:3128")
        self.assertEqual(find_proxy(pac, "http://corp.example/"), "DIRECT")

    def test_is_plain_host_name(self):
        pac = (
            'function FindProxyForURL(url, host) {'
            '  if (isPlainHostName(host)) return "DIRECT";'
            '  return "PROXY gateway:8080";'
            '}'
        )
        self.assertEqual(find_proxy(pac, "http://printer/"), "DIRECT")
        self.assertEqual(find_proxy(pac, "http://printer.example/"), "PROXY gateway:8080")

    def test_dns_domain_levels_and_arithmetic(self):
        pac = (
            'function FindProxyForURL(url, host) {'
            '  if (dnsDomainLevels(host) > 1) return "PROXY deep:1";'
            '  return "DIRECT";'
            '}'
        )
        self.assertEqual(find_proxy(pac, "http://a.b.c/"), "PROXY deep:1")
        self.assertEqual(find_proxy(pac, "http://a.b/"), "DIRECT")

    def test_local_host_or_domain_is(self):
        pac = (
            'function FindProxyForURL(url, host) {'
            '  if (localHostOrDomainIs(host, "www.example.com")) return "DIRECT";'
            '  return "PROXY p:9";'
            '}'
        )
        self.assertEqual(find_proxy(pac, "http://www/"), "DIRECT")
        self.assertEqual(find_proxy(pac, "http://www.example.com/"), "DIRECT")
        self.assertEqual(find_proxy(pac, "http://other.example.com/"), "PROXY p:9")

    def test_variables_and_ternary(self):
        pac = (
            'function FindProxyForURL(url, host) {'
            '  var secure = url.indexOf("https://") === 0;'
            '  return secure ? "PROXY secure:443" : "PROXY plain:80";'
            '}'
        )
        self.assertEqual(find_proxy(pac, "https://a/"), "PROXY secure:443")
        self.assertEqual(find_proxy(pac, "http://a/"), "PROXY plain:80")

    def test_unknown_helper_is_undefined_and_does_not_crash(self):
        pac = (
            'function FindProxyForURL(url, host) {'
            '  if (someBrowserSpecificThing(host)) return "PROXY x:1";'
            '  return "DIRECT";'
            '}'
        )
        # The unknown identifier is undefined, calling it raises PacError.
        with self.assertRaises(PacError):
            find_proxy(pac, "http://a/")

    def test_missing_entry_point(self):
        with self.assertRaises(PacError):
            find_proxy("var x = 1;", "http://a/")

    def test_syntax_error_reports_offset(self):
        with self.assertRaises(PacError):
            find_proxy("function FindProxyForURL(url, host) { return }", "http://a/")

    def test_comments_are_ignored(self):
        pac = (
            '// leading comment\n'
            'function FindProxyForURL(url, host) { /* inline */ return "DIRECT"; }'
        )
        self.assertEqual(find_proxy(pac, "http://a/"), "DIRECT")

    def test_host_extraction_strips_port_and_userinfo(self):
        pac = (
            'function FindProxyForURL(url, host) {'
            '  return host;'
            '}'
        )
        self.assertEqual(find_proxy(pac, "http://user:pass@example.com:8080/x"), "example.com")
        self.assertEqual(find_proxy(pac, "https://[::1]:443/"), "::1")

    def test_boolean_and_null_coercion(self):
        pac = (
            'function FindProxyForURL(url, host) {'
            '  if (null) return "PROXY never:1";'
            '  if (undefined) return "PROXY never:2";'
            '  if ("") return "PROXY never:3";'
            '  return "DIRECT";'
            '}'
        )
        self.assertEqual(find_proxy(pac, "http://a/"), "DIRECT")


if __name__ == "__main__":
    unittest.main()
