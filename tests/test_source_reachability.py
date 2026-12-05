"""Tests that every dataset's source and homepage are still reachable.

A download fails for two very different reasons: the package is wrong,
or the source moved. Checking the retrieval endpoints separately tells
those apart, and catches a source that has gone away before a user
meets it halfway through a download.

The homepage is checked too: it is copied into every
``dataset_description.json`` a download writes, so a rotted one is
reproduced into every dataset built afterwards. A deep link that
redirects to the site root still answers 200, so the final URL is
compared with the declared one.

These make one request per URL and download nothing, so they run in CI.
Each request is made by ``curl``, which reports a failed connection
in its exit status, under the User-Agent the package's own downloads
send. A host that refuses the connection is reported as a skip: an
unreachable network is not a defect in this package. A 5xx and a
timeout are treated the same way, because a host declining to serve or
answering slowly says something about itself and nothing about the
declared URL. VGG rate-limit with an Apache ``mod_qos`` page carrying a
500, and ecoset's homepage answers in anywhere from two to twenty-two
seconds. The rot these are here for reports itself as a 404, or as a
redirect to the site root.
"""

import subprocess
from urllib.parse import urlparse

import pytest
import requests

from dnndatasets.builtin import register_builtin_datasets
from dnndatasets.registry import get_dataset_info, list_available_datasets

# Seconds to wait for a host. ecoset's answers have been measured at
# anywhere from two to twenty-two seconds, so the margin is generous
# and a host that still does not answer is reported as a skip.
_TIMEOUT = 45

# curl's exit status when the time limit is reached.
_CURL_TIMED_OUT = 28


@pytest.fixture(scope="module", autouse=True)
def registry():
    """The built-in datasets, registered once for the module."""
    register_builtin_datasets()


def _endpoints():
    """Return every declared retrieval endpoint, with its dataset."""
    register_builtin_datasets()
    pairs = []
    for name in sorted(list_available_datasets()):
        for url in getattr(get_dataset_info(name), "source_urls", ()) or ():
            pairs.append((name, url))
    return pairs


def test_every_dataset_declares_where_its_data_comes_from():
    """Every registered dataset declares at least one source URL."""
    register_builtin_datasets()
    undeclared = sorted(
        name
        for name in list_available_datasets()
        if not getattr(get_dataset_info(name), "source_urls", None)
    )

    assert undeclared == []


def _homepages():
    """Return every declared homepage, with the datasets declaring it.

    Datasets that declare the same homepage share one entry, since one
    request checks them all.
    """
    register_builtin_datasets()
    declared = {}
    for name in sorted(list_available_datasets()):
        url = getattr(get_dataset_info(name), "homepage", None)
        if url:
            declared.setdefault(url, []).append(name)
    return [("/".join(names), url) for url, names in declared.items()]


def _curl(url, method):
    """Request ``url`` with curl, following redirects, and return the
    completed process.

    The body is discarded; standard output carries the final status
    and the URL finally served. A ``HEAD`` request is made with
    ``--head``. The User-Agent is the one ``requests`` sends, which is
    what the package's downloads present to a host.
    """
    command = [
        "curl",
        "--silent",
        "--show-error",
        "--location",
        "--max-time",
        str(_TIMEOUT),
        "--user-agent",
        requests.utils.default_user_agent(),
        "--output",
        "/dev/null",
        "--write-out",
        "%{http_code} %{url_effective}",
    ]
    if method == "HEAD":
        command.append("--head")
    return subprocess.run(
        command + [url], capture_output=True, text=True, check=False
    )


def _resolve(url, method="GET"):
    """Return the status and the URL finally served, or skip.

    Three answers say something about the host and nothing about the
    declared URL, and each is reported as a skip. A refused connection
    means this machine cannot reach the host, behind a proxy say. A
    5xx means the host is declining to serve; the page may exist. VGG
    rate-limit with an Apache ``mod_qos`` page carrying a 500, which is
    what reaching for VGGSound's homepage too often returns. A timeout
    cannot tell a slow host from an absent one; ecoset's homepage
    answers in anywhere from two to twenty-two seconds.

    What remains is the rot these tests are for: a 404, or a redirect
    to the site root.
    """
    result = _curl(url, method)
    if result.returncode == _CURL_TIMED_OUT:
        pytest.skip(
            f"{url} did not answer within {_TIMEOUT} seconds, which "
            "says the host is slow; it does not say the page is gone"
        )
    if result.returncode != 0:
        pytest.skip(f"{url} is unreachable from here: {result.stderr.strip()}")
    code, served = result.stdout.split(" ", 1)
    status = int(code)
    if status >= 500:
        pytest.skip(
            f"{url} answered {status}, so the host is declining "
            "to serve; the page may exist"
        )
    return status, served


def test_every_dataset_declares_a_homepage():
    """The homepage is written into every dataset built from a source."""
    register_builtin_datasets()
    undeclared = sorted(
        name
        for name in list_available_datasets()
        if not getattr(get_dataset_info(name), "homepage", None)
    )

    assert undeclared == []


@pytest.mark.parametrize(
    "name,url", _homepages(), ids=lambda value: str(value)[:40]
)
def test_the_homepage_is_reachable_where_it_is_declared(name, url):
    """A 404 means the page named in every record is not there, and a
    page that has moved often redirects to the site's front page.

    The status of such a redirect is 200, so the path of the URL
    finally served is checked, for every homepage that declares a
    path. What this cannot see is a host that answers 5xx permanently,
    since that is reported as a skip.
    """
    status, served = _resolve(url)

    assert status != 404, f"{name}: {url} is gone"
    assert status < 400, f"{name}: {url} answered {status}"
    if urlparse(url).path.strip("/"):
        assert urlparse(served).path.strip("/"), (
            f"{name}: {url} redirects to {served}, so the page it named "
            f"is no longer there"
        )


@pytest.mark.parametrize(
    "name,url", _endpoints(), ids=lambda value: str(value)[:40]
)
def test_the_source_is_reachable(name, url):
    """A 404 means the source moved, not that the package is broken.

    An unreachable network, a 5xx or a slow host is reported as a skip,
    as in the homepage check.
    """
    status, _ = _resolve(url, method="HEAD")

    assert status != 404, f"{name}: {url} is gone"
    assert status < 400, f"{name}: {url} answered {status}"
