"""Every assumption about the simulated town, in one place.

Each setting carries what it means, why it has its value, the public source behind it (if there
is one) and the range the sensitivity check may draw from. ``docs/assumptions.md`` is generated
from this file, so the documentation cannot drift away from the code.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, fields
from typing import Any

SOURCES = {
    "household-size": "Eurostat, distribution of households by size (`ilc_lvph03`), EU-27, 2025",
    "devices-used": (
        "Eurostat, individuals by device used to access the internet (`isoc_ci_dev_i`), EU-27, 2025"
    ),
    "home-connection": (
        "Eurostat, households by type of internet connection (`isoc_ci_it_h`), EU-27, 2021"
    ),
    "employment": (
        "Eurostat, employment rate (`lfsi_emp_a`) and population by age (`demo_pjanind`), "
        "EU-27, 2025"
    ),
    "home-office": "Eurostat, employed persons working from home (`lfsa_ehomp`), EU-27, 2025",
    "shift-work": "Eurostat, employees working shifts (`lfsa_ewpshi`), EU-27, 2025",
    "company-size": (
        "Eurostat, enterprise statistics by size class (`sbs_sc_ovw`), EU-27, 2024; the class "
        "50-249 is the total minus the other classes"
    ),
    "address-changes": (
        "[Padmanabhan et al., Reasons Dynamic Addresses Change, IMC 2016]"
        "(https://thunderping.cs.umd.edu/papers/imc16-addresses.pdf)"
    ),
    "carrier-nat": (
        "[Richter et al., A Multi-perspective Analysis of Carrier-Grade NAT Deployment, IMC 2016]"
        "(https://arxiv.org/abs/1605.05606)"
    ),
    "europol": (
        "[Europol EC3, Carrier Grade NAT and crime attribution online, RIPE 74, 2017]"
        "(https://ripe74.ripe.net/presentations/125-CGN-presentation-Greg-Mounier-EC3-RIPE-74-Budapest.pdf)"
    ),
    "rfc6888": (
        "[RFC 6888, Common Requirements for Carrier-Grade NATs]"
        "(https://www.rfc-editor.org/rfc/rfc6888)"
    ),
    "wifi-share": (
        "Ofcom, Mobile Matters 2020, as reported by [ISPreview]"
        "(https://www.ispreview.co.uk/index.php/2020/10/ofcom-reveals-key-uk-mobile-network-and-wifi-usage-trends.html)"
    ),
    "vpn-use": (
        "Ofcom, Online Nation 2025, as reported by [ISPreview]"
        "(https://www.ispreview.co.uk/index.php/2025/12/ofcom-finds-uk-adults-now-spend-over-4-5-hours-online-each-day.html)"
    ),
    "cookie-deletion": (
        "[comScore, The Impact of Cookie Deletion on Site-Server and Ad-Server Metrics, 2007]"
        "(https://www.askapache.com/s/s.askapache.net/pdf/cookie_deletion_white_paper.pdf)"
    ),
    "living-apart": (
        "[Liefbroer, Poortman and Seltzer, Demographic Research 32(8), 2015]"
        "(https://www.demographic-research.org/volumes/vol32/8/32-8.pdf)"
    ),
    "home-proxies": (
        "[Mi et al., Resident Evil: Understanding Residential IP Proxy as a Dark Service, "
        "IEEE S&P 2019](https://cse.buffalo.edu/faculty/xmi/publication/resi_sp/)"
    ),
}


@dataclass(frozen=True)
class Assumption:
    """The documentation of one setting."""

    name: str
    value: Any
    group: str
    meaning: str
    why: str
    sources: tuple[str, ...]
    """Keys of ``SOURCES``; empty for a guess."""
    tried: tuple[float, float] | None
    """The range the sensitivity check draws from."""


def _setting[T](
    default: T,
    group: str,
    meaning: str,
    why: str,
    *,
    source: str | tuple[str, ...] = (),
    tried: tuple[float, float] | None = None,
) -> T:
    sources = (source,) if isinstance(source, str) else source
    unknown = set(sources) - set(SOURCES)
    if unknown:
        raise KeyError(f"{unknown} is not in SOURCES")
    metadata = {"group": group, "meaning": meaning, "why": why, "sources": sources, "tried": tried}
    return field(default=default, metadata=metadata)


@dataclass(frozen=True)
class Kind:
    """How a kind of device is used. All numbers here are assumptions."""

    activity: float  # visits compared with the average device
    hours: tuple[int, ...]  # 24 weights: when in the day the visits happen


KINDS = {
    "phone": Kind(
        1.6, (2, 1, 1, 1, 1, 2, 5, 8, 8, 7, 7, 7, 8, 8, 7, 7, 8, 9, 10, 11, 12, 12, 9, 5)
    ),
    "laptop": Kind(0.9, (1, 0, 0, 0, 0, 0, 1, 3, 6, 8, 8, 8, 7, 7, 8, 8, 7, 6, 7, 9, 10, 9, 6, 3)),
    "tablet": Kind(
        0.6, (1, 0, 0, 0, 0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 4, 5, 6, 7, 9, 11, 12, 10, 6, 3)
    ),
    "desktop": Kind(
        0.9, (1, 0, 0, 0, 0, 0, 1, 3, 5, 6, 6, 6, 5, 5, 6, 6, 7, 8, 9, 10, 10, 9, 6, 3)
    ),
    "tv": Kind(0.6, (1, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 5, 7, 10, 13, 14, 13, 8, 4)),
}

PEOPLE = "People"
DEVICES = "Devices"
LINES = "Home lines"
MOBILE = "Mobile networks"
AWAY = "Away from home"
PRIVACY = "Cookies and VPN"
ROBOTS = "Automated clients"


@dataclass(frozen=True)
class Town:
    """A town of homes, people and devices that all visit the same web site."""

    households: int = _setting(
        2_000, PEOPLE, "homes in the town", "large enough for stable shares, small enough to repeat"
    )
    days: int = _setting(28, PEOPLE, "days of log", "four whole weeks; the results vary it")

    # ---------------------------------------------------------------------------------- people
    household_size: tuple[float, ...] = _setting(
        (0.356, 0.302, 0.154, 0.127, 0.042, 0.019),
        PEOPLE,
        "share of homes with 1, 2, 3, 4, 5 and 6 people",
        "the last class of the source is 6 or more",
        source="household-size",
    )
    employed: float = _setting(
        0.56,
        PEOPLE,
        "share of adults with a job",
        "71.0% of people aged 15 to 64, who are 63.7% of the population; adults are 80.3%",
        source="employment",
        tried=(0.40, 0.75),
    )
    home_office_always: float = _setting(
        0.088,
        PEOPLE,
        "share of workers who work at home every day",
        "'usually' in the source",
        source="home-office",
        tried=(0.02, 0.30),
    )
    home_office_sometimes: float = _setting(
        0.142,
        PEOPLE,
        "share of workers who work at home two days a week",
        "'sometimes' in the source; two days is an assumption",
        source="home-office",
        tried=(0.05, 0.40),
    )
    shift_work: float = _setting(
        0.174,
        PEOPLE,
        "share of workers on changing early, late and night shifts",
        "they break the rule that people are at home in the evening",
        source="shift-work",
        tried=(0.0, 0.40),
    )
    partner_elsewhere: float = _setting(
        0.09,
        PEOPLE,
        "share of adults whose partner lives in another home",
        "close to ten percent in Western Europe, around five in the East",
        source="living-apart",
        tried=(0.0, 0.18),
    )
    partner_nights: float = _setting(
        2.5,
        PEOPLE,
        "nights a week spent at the partner's home",
        "assumption",
        tried=(1.0, 4.5),
    )

    # --------------------------------------------------------------------------------- devices
    phone: float = _setting(
        0.90,
        DEVICES,
        "share of people with a phone",
        "90% go online with one",
        source="devices-used",
    )
    laptop: float = _setting(
        0.56,
        DEVICES,
        "share of people with a laptop",
        "56% go online with one",
        source="devices-used",
    )
    tablet: float = _setting(
        0.31,
        DEVICES,
        "share of people with a tablet",
        "31% go online with one",
        source="devices-used",
    )
    desktop: float = _setting(
        0.31,
        DEVICES,
        "share of homes with a desktop computer",
        "31% use one",
        source="devices-used",
    )
    tv: float = _setting(
        0.39,
        DEVICES,
        "share of homes with a connected TV or console",
        "39% go online with a TV, console or similar device",
        source="devices-used",
    )
    visits_per_day: float = _setting(
        2.0,
        DEVICES,
        "visits a device pays to the site on an average day",
        "assumption: a popular site; single devices vary widely around it",
        tried=(0.5, 5.0),
    )

    # ------------------------------------------------------------------------------ home lines
    mobile_only: float = _setting(
        0.14,
        LINES,
        "share of homes online through a mobile network only",
        "90.2% of homes have broadband, 77.8% have fixed broadband",
        source="home-connection",
        tried=(0.02, 0.30),
    )
    shared_line: float = _setting(
        0.10,
        LINES,
        "share of homes on a fixed line behind a carrier-grade NAT",
        "17-18% of the networks that serve homes use it, mostly for a part of their customers",
        source="carrier-nat",
        tried=(0.0, 0.40),
    )
    homes_per_shared_address: int = _setting(
        64,
        LINES,
        "homes behind one shared address",
        "the number for blocks of 1,024 ports; operators in Belgium agreed on at most 16",
        source=("carrier-nat", "europol"),
        tried=(16, 512),
    )
    shared_address_days: float = _setting(
        3.0,
        LINES,
        "days until such a home moves to another shared address",
        "the NAT keeps a customer on one address while connections are open; the time is assumed",
        source="rfc6888",
        tried=(1.0, 28.0),
    )
    daily_change: float = _setting(
        0.15,
        LINES,
        "share of homes that get a new address every 24 hours",
        "8.5% of the probes with dynamic addresses worldwide, most lines in Germany",
        source="address-changes",
        tried=(0.0, 0.60),
    )
    weekly_change: float = _setting(
        0.05,
        LINES,
        "share of homes that get a new address every week",
        "5.4% of the probes with dynamic addresses",
        source="address-changes",
        tried=(0.0, 0.20),
    )
    days_between_changes: float = _setting(
        45.0,
        LINES,
        "days between address changes on the other lines",
        "after outages and restarts; the source finds weeks to months, the mean is assumed",
        source="address-changes",
        tried=(14.0, 180.0),
    )
    spare_addresses: float = _setting(
        0.25,
        LINES,
        "free addresses per customer in a provider's pool",
        "assumption: decides how soon a released address serves another home",
        tried=(0.05, 1.0),
    )

    # ------------------------------------------------------------------------- mobile networks
    phones_per_mobile_address: int = _setting(
        150,
        MOBILE,
        "customers behind one address of a mobile network",
        "'hundreds/thousands of subscribers' behind one address",
        source="europol",
        tried=(30, 1_000),
    )
    mobile_address_hours: float = _setting(
        6.0,
        MOBILE,
        "hours a phone keeps its mobile address",
        "assumption: until the connection is set up again",
        tried=(1.0, 48.0),
    )
    wifi_at_home: float = _setting(
        0.85,
        MOBILE,
        "share of a phone's visits at home that use the home Wi-Fi",
        "chosen so that phones are on Wi-Fi about 65% of the time overall",
        source="wifi-share",
        tried=(0.55, 0.98),
    )

    # -------------------------------------------------------------------------- away from home
    workplace_size: tuple[float, ...] = _setting(
        (0.296, 0.186, 0.153, 0.365),
        AWAY,
        "share of workers in workplaces of 1-9, 10-49, 50-249 and 250 or more people",
        "a small office looks like a home",
        source="company-size",
    )
    wifi_at_work: float = _setting(
        0.5,
        AWAY,
        "share of workers whose phone uses the network of the workplace",
        "assumption",
        tried=(0.1, 0.9),
    )
    laptop_to_work: float = _setting(
        0.4, AWAY, "share of workers' laptops that travel to work", "assumption", tried=(0.1, 0.8)
    )
    office_computers: float = _setting(
        0.2,
        AWAY,
        "office computers per worker, which belong to no home",
        "assumption",
        tried=(0.0, 0.6),
    )
    cafes: float = _setting(
        2.0, AWAY, "places with public Wi-Fi per 1,000 homes", "assumption", tried=(0.5, 8.0)
    )
    cafe_visits: float = _setting(
        1.0, AWAY, "visits to such a place per person and week", "assumption", tried=(0.2, 3.0)
    )
    wifi_in_cafe: float = _setting(
        0.3,
        AWAY,
        "share of these visits with the public Wi-Fi in use",
        "assumption",
        tried=(0.1, 0.8),
    )
    guest_evenings: float = _setting(
        0.7,
        AWAY,
        "evenings a week as a guest in one of three homes",
        "assumption",
        tried=(0.2, 2.0),
    )
    wifi_as_guest: float = _setting(
        0.6, AWAY, "share of guests' visits over the host's Wi-Fi", "assumption", tried=(0.2, 0.95)
    )

    # ------------------------------------------------------------------------- cookies and VPN
    vpn: float = _setting(
        0.03,
        PRIVACY,
        "share of phones and computers that always use a VPN",
        "0.65 to 1.4 million daily users of VPN apps in the UK in 2025, 1-2% of the people",
        source="vpn-use",
        tried=(0.0, 0.12),
    )
    devices_per_vpn_exit: int = _setting(
        8,
        PRIVACY,
        "devices of the town behind one VPN address",
        "assumption: few enough to look like a home",
        tried=(2, 40),
    )
    vpn_exit_days: float = _setting(
        7.0, PRIVACY, "days until a VPN picks another address", "assumption", tried=(1.0, 28.0)
    )
    serial_deleters: float = _setting(
        0.071,
        PRIVACY,
        "share of personal devices that delete their cookies again and again",
        "7.1% of home computers had four or more resets in a month, 11.5 on average",
        source="cookie-deletion",
        tried=(0.0, 0.25),
    )
    cookie_resets: float = _setting(
        0.30,
        PRIVACY,
        "cookie resets per month on the other personal devices",
        "leaves 69% of devices without a reset, as measured",
        source="cookie-deletion",
        tried=(0.0, 1.5),
    )
    second_browser: float = _setting(
        0.30,
        PRIVACY,
        "share of personal devices with a second browser, which has a cookie of its own",
        "computers without a reset still showed 1.5 cookies on average, from several browsers or "
        "accounts; that it gets 30% of the visits is assumed",
        source="cookie-deletion",
        tried=(0.0, 0.60),
    )

    # ----------------------------------------------------------------------- automated clients
    crawlers: float = _setting(
        2.0,
        ROBOTS,
        "crawlers per 1,000 homes that keep no cookies: each request looks like a new device",
        "assumption",
        tried=(0.0, 10.0),
    )
    proxy_robots: float = _setting(
        1.0,
        ROBOTS,
        "robots per 1,000 homes that keep a cookie and surf through other people's home lines",
        "a trade with six million addresses, most of them homes; the number per town is assumed",
        source="home-proxies",
        tried=(0.0, 5.0),
    )

    def __post_init__(self) -> None:
        if self.households < 1 or self.days < 1:
            raise ValueError("a town needs at least one home and one day")
        for name in ("household_size", "workplace_size"):
            shares = getattr(self, name)
            if min(shares) < 0 or abs(sum(shares) - 1) > 1e-6:
                raise ValueError(f"{name} must be shares that add up to 1, got {shares}")
        if len(self.workplace_size) != 4:
            raise ValueError("workplace_size needs four classes")
        lines = self.mobile_only + self.shared_line + self.daily_change + self.weekly_change
        if lines > 1 + 1e-9:
            raise ValueError("the shares of the home lines add up to more than 1")
        for assumption in assumptions(self):
            values = assumption.value if isinstance(assumption.value, tuple) else [assumption.value]
            if any(value < 0 for value in values):
                raise ValueError(f"{assumption.name} must not be negative")


def assumptions(town: Town) -> Iterator[Assumption]:
    """The settings of a town together with their documentation, in the order of the file."""
    for spec in fields(town):
        yield Assumption(name=spec.name, value=getattr(town, spec.name), **spec.metadata)
