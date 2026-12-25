"""A simulated town whose households are known.

:func:`simulate` returns what a web server would log (a time, a cookie, a kind of device and a
hashed address) together with the truth the server never sees. Real logs of this kind are
personal data, and no real log says who lives with whom.

Every part of the town draws from its own random stream. Switching one disturbance off therefore
leaves the rest of the town as it was, and two towns can be compared like with like.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import numpy.typing as npt
import polars as pl

from samehome.town import KINDS, Town

type Ints = npt.NDArray[np.int64]
type Floats = npt.NDArray[np.float64]
type Bools = npt.NDArray[np.bool_]

START = datetime(2026, 2, 2)  # a Monday; all times are local times
HOUR = 3_600
DAY = 24 * HOUR
WEEK = 7 * DAY

KIND_NAMES = tuple(KINDS)
PHONE, LAPTOP, TABLET, DESKTOP, TV = range(5)

LINES = ("mobile", "shared", "daily", "weekly", "lasting")  # how a home is connected
MOBILE, SHARED, DAILY, WEEKLY, LASTING = range(5)

AT_HOME, OUT = 0, 1  # where a person is; higher numbers are workplaces, cafes and other homes
NOBODY = -1

# Details of the simulation that are too small to be settings of the town.
MOBILE_NETWORKS = 3
FRIENDS = 3  # homes a person visits
WIFI_AT_PARTNERS = 0.95
VISITS_IN_SECOND_BROWSER = 0.3
PAGES_PER_VISIT = 2.5
CRAWLER_REQUESTS = 20  # a day, each with a new cookie
ROBOT_VISITS = 60  # a day, each through another home


@dataclass(frozen=True)
class Simulation:
    """The log of one town, and the truth behind it."""

    events: pl.DataFrame
    """What the web server sees: time, cookie, kind, address."""
    cookies: pl.DataFrame
    """The truth: cookie, kind, device, household. No household: an office computer or a robot."""
    homes: pl.DataFrame
    """household, people, line."""
    addresses: pl.DataFrame
    """address, network: what stood behind each address."""
    through_home: pl.Series
    """For every event the household whose line carried it; empty on any other network."""


def simulate(town: Town, seed: int = 0) -> Simulation:
    """Let the town live for ``town.days`` days and log every visit to the site."""
    streams = _Streams(seed)
    people = _people(town, streams)
    devices = _devices(town, people, streams)
    places = _places(town, people, streams)
    network = _Network(town, seed, devices, places, streams)
    visits = _join(
        _visits_by_people(town, people, devices, places, network, streams),
        _visits_by_office_computers(town, devices, network, streams),
        _visits_by_robots(town, devices, network, streams),
        _visits_by_crawlers(town, network, streams),
    )
    cookie = _cookies(town, devices, visits, streams)

    # A visit is one or more page views from the same address. Crawlers ask for one page.
    rng = streams("pages")
    count = len(visits.device)
    more = np.where(visits.device >= 0, rng.geometric(1 / PAGES_PER_VISIT, count) - 1, 0)
    visit = np.concatenate([np.arange(count), np.repeat(np.arange(count), more)])
    delay = np.concatenate([np.zeros(count, np.int64), rng.integers(5, 600, more.sum())])
    seconds = visits.seconds[visit] + delay
    in_log = np.flatnonzero(seconds < town.days * DAY)
    order = in_log[np.argsort(seconds[in_log], kind="stable")]
    visit = visit[order]
    log = _Visits(visits.device[visit], seconds[order], visits.address[visit], visits.door[visit])
    return _tables(seed, people, devices, network, log, cookie[visit])


class _Streams:
    """One independent random generator for every named part of the simulation."""

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def __call__(self, name: str) -> np.random.Generator:
        return np.random.default_rng([self.seed, zlib.crc32(name.encode())])


def _mix(seed: int, name: str, *parts: Ints) -> npt.NDArray[np.uint64]:
    """A random-looking but reproducible 64-bit number per combination (splitmix64)."""
    state = np.full(len(parts[0]), 0, dtype=np.uint64)
    for part in (np.array(seed), np.array(zlib.crc32(name.encode())), *parts):
        state = (state ^ part.astype(np.uint64)) + np.uint64(0x9E3779B97F4A7C15)
        state = (state ^ (state >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        state = (state ^ (state >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        state = state ^ (state >> np.uint64(31))
    return state


def _pick(seed: int, name: str, count: int, *parts: Ints) -> Ints:
    """One of ``count`` options, always the same one for the same combination of ``parts``."""
    return (_mix(seed, name, *parts) % np.uint64(count)).astype(np.int64)


# ------------------------------------------------------------------------------------- people


@dataclass(frozen=True)
class _People:
    home: Ints  # sorted, so the people of one home are neighbours
    first: Ints  # the first person of each home
    adult: Bools
    shift: Bools
    office_days: Floats  # chance of going to the workplace on a working day
    workplace: Ints  # NOBODY's for people who never go to one
    workplaces: int
    friends: Ints  # FRIENDS homes per person
    partner: Ints  # the home of a partner this person stays with, or NOBODY


def _people(town: Town, streams: _Streams) -> _People:
    rng = streams("people")
    sizes = rng.choice(
        np.arange(1, len(town.household_size) + 1), size=town.households, p=town.household_size
    )
    home = np.repeat(np.arange(town.households), sizes)
    first = np.cumsum(sizes) - sizes
    count = len(home)
    position = np.arange(count) - first[home]
    # Most second people are partners, most further ones children: 20% are under 20, as in the EU.
    chance = np.where(position == 0, 1.0, np.where(position == 1, 0.95, 0.30))
    adult = rng.random(count) < chance

    worker = adult & (rng.random(count) < town.employed)
    shift = worker & (rng.random(count) < town.shift_work)
    draw = rng.random(count)
    office_days = np.where(draw < town.home_office_always + town.home_office_sometimes, 0.6, 1.0)
    office_days[draw < town.home_office_always] = 0.0
    office_days[shift] = 1.0
    workplace, workplaces = _workplaces(town, worker & (office_days > 0), streams("workplaces"))

    # Partners who live apart: single adults, paired up; the first of a pair visits the second.
    single = np.flatnonzero(adult & ((sizes[home] == 1) | (position > 1)))
    pairs = min(round(town.partner_elsewhere * adult.sum() / 2), len(single) // 2)
    couple = rng.permutation(single)[: 2 * pairs].reshape(2, pairs)
    partner = np.full(count, NOBODY, np.int64)
    partner[couple[0]] = home[couple[1]]

    # Any home but one's own: shift the homes from the own one upwards by one.
    friends = rng.integers(0, max(town.households - 1, 1), (count, FRIENDS))
    friends += friends >= home[:, None]
    friends %= town.households
    return _People(home, first, adult, shift, office_days, workplace, workplaces, friends, partner)


def _workplaces(town: Town, commutes: Bools, rng: np.random.Generator) -> tuple[Ints, int]:
    """Send every commuter to a workplace, small and large ones in the shares of the town."""
    people = rng.permutation(np.flatnonzero(commutes))
    size_class = rng.choice(len(town.workplace_size), size=len(people), p=town.workplace_size)
    workplace = np.full(len(commutes), NOBODY, np.int64)
    opened = 0
    for index, (smallest, largest) in enumerate(((1, 9), (10, 49), (50, 249), (250, 1_000))):
        staff = people[size_class == index]
        sizes: list[int] = []
        while sum(sizes) < len(staff):
            sizes.append(round(math.exp(rng.uniform(math.log(smallest), math.log(largest)))))
        workplace[staff] = opened + np.repeat(np.arange(len(sizes)), sizes)[: len(staff)]
        opened += len(sizes)
    return workplace, opened


# ------------------------------------------------------------------------------------ devices


@dataclass(frozen=True)
class _Devices:
    """The devices of the homes, then the office computers, then the robots with a cookie."""

    kind: Ints
    owner: Ints  # NOBODY for devices the whole home shares
    home: Ints  # NOBODY's for office computers and robots
    workplace: Ints  # of an office computer
    activity: Floats
    wifi_at_home: Floats
    uses_vpn: Bools
    travels: Bools  # a laptop that goes to work
    resets: Floats  # cookie resets per day
    second_browser: Bools
    in_homes: int
    in_offices: int

    def __len__(self) -> int:
        return len(self.kind)


def _devices(town: Town, people: _People, streams: _Streams) -> _Devices:
    persons, homes = np.arange(len(people.home)), np.arange(town.households)
    shared = np.full(town.households, NOBODY, np.int64)
    # One slot for every device that could exist; the shares of the town decide which ones do.
    slots = (
        (PHONE, town.phone, persons, people.home),
        (LAPTOP, town.laptop, persons, people.home),
        (TABLET, town.tablet, persons, people.home),
        (DESKTOP, town.desktop, shared, homes),
        (TV, town.tv, shared, homes),
    )
    kind = np.concatenate([np.full(len(home), index) for index, _, _, home in slots])
    share = np.concatenate([np.full(len(home), share) for _, share, _, home in slots])
    owner = np.concatenate([owner for _, _, owner, _ in slots])
    home = np.concatenate([home for _, _, _, home in slots])

    rng = streams("devices")
    count = len(kind)
    exists = np.flatnonzero(rng.random(count) < share)
    activity = rng.gamma(1.5, 1 / 1.5, count)  # some devices are used daily, some hardly ever
    wifi = np.where(kind == PHONE, _beta(town.wifi_at_home, rng, count), 1.0)
    uses_vpn = (rng.random(count) < town.vpn) & (kind != TV) & (kind != TABLET)
    commutes = (owner >= 0) & (people.workplace[owner] >= 0)
    travels = (kind == LAPTOP) & commutes & (rng.random(count) < town.laptop_to_work)
    serial = rng.random(count) < town.serial_deleters
    resets = np.where(serial, 11.5, town.cookie_resets) / 28
    resets[kind == TV] = 0
    second = (streams("browsers").random(count) < town.second_browser) & (kind != TV)

    rng = streams("office computers")
    commuters = np.flatnonzero(people.workplace >= 0)
    offices = round(town.office_computers * len(commuters))
    desks = people.workplace[commuters[rng.integers(0, max(len(commuters), 1), offices)]]
    robots = round(town.proxy_robots * town.households / 1_000)
    others = offices + robots
    no, nowhere = np.zeros(others, bool), np.full(others, NOBODY, np.int64)
    return _Devices(
        kind=np.concatenate([kind[exists], np.full(others, DESKTOP)]),
        owner=np.concatenate([owner[exists], nowhere]),
        home=np.concatenate([home[exists], nowhere]),
        workplace=np.concatenate(
            [np.full(len(exists), NOBODY), desks, np.full(robots, NOBODY)], dtype=np.int64
        ),
        activity=np.concatenate([activity[exists], rng.gamma(1.5, 1 / 1.5, others)]),
        wifi_at_home=np.concatenate([wifi[exists], np.ones(others)]),
        uses_vpn=np.concatenate([uses_vpn[exists], no]),
        travels=np.concatenate([travels[exists], no]),
        resets=np.concatenate(
            [resets[exists], np.full(offices, town.cookie_resets / 28), np.zeros(robots)]
        ),
        second_browser=np.concatenate([second[exists], no]),
        in_homes=len(exists),
        in_offices=offices,
    )


def _beta(mean: float, rng: np.random.Generator, count: int) -> Floats:
    """Shares that differ from phone to phone around ``mean``; 0 and 1 stay exact."""
    if mean in (0.0, 1.0):
        return np.full(count, mean)
    return rng.beta(4 * mean, 4 * (1 - mean), count)


# ------------------------------------------------------------------------------ daily routines


@dataclass(frozen=True)
class _Places:
    where: npt.NDArray[np.int32]  # people x hours: AT_HOME, OUT, a workplace, a cafe or a home
    someone_home: Bools  # homes x hours
    first_cafe: int
    first_home: int  # guests are at place first_home + household


class _Diary:
    """Where everybody is in every hour. Later entries overwrite earlier ones."""

    def __init__(self, people: int, days: int) -> None:
        self.where = np.full((people, 24 * days), AT_HOME, np.int32)

    def enter(self, person: Ints, start: Ints, hours: Ints | int, place: Ints | int) -> None:
        places = np.broadcast_to(place, person.shape)
        for offset in range(int(np.max(hours, initial=0))):
            hour = start + offset
            now = (offset < hours) & (hour >= 0) & (hour < self.where.shape[1])
            self.where[person[now], hour[now]] = places[now]

    def work(self, person: Ints, start: Ints, workplace: Ints) -> None:
        """Eight hours at the workplace, with an hour on the road before and after."""
        self.enter(person, start - 1, 10, OUT)
        self.enter(person, start, 8, 2 + workplace[person])


def _places(town: Town, people: _People, streams: _Streams) -> _Places:
    count, days = len(people.home), town.days
    diary = _Diary(count, days)
    cafes = max(1, round(town.cafes * town.households / 1_000))
    first_cafe = 2 + people.workplaces
    first_home = first_cafe + cafes
    workday = (np.arange(days) % 7 < 5)[None, :]

    rng = streams("errands")
    person, day = np.nonzero(rng.random((count, days)) < 0.7)
    diary.enter(person, 24 * day + rng.integers(9, 18, len(day)), rng.integers(1, 4, len(day)), OUT)
    pupil, day = np.nonzero(~people.adult[:, None] & workday)
    diary.enter(pupil, 24 * day + 8, 6, OUT)

    rng = streams("cafes")
    person, day = np.nonzero(rng.random((count, days)) < town.cafe_visits / 7)
    popularity = 1 / np.arange(1, cafes + 1)
    cafe = rng.choice(cafes, size=len(day), p=popularity / popularity.sum())
    diary.enter(person, 24 * day + rng.integers(10, 20, len(day)), 1, first_cafe + cafe)

    rng = streams("work")
    goes = rng.random((count, days)) < people.office_days[:, None]
    goes &= (people.workplace >= 0)[:, None]
    starts = np.clip(np.rint(rng.normal(8, 1, (count, days))), 6, 10).astype(np.int64)
    person, day = np.nonzero(goes & ~people.shift[:, None] & workday)
    diary.work(person, 24 * day + starts[person, day], people.workplace)
    shift_start = 6 + 8 * rng.integers(0, 3, (count, days // 7 + 1))  # a new shift every week
    person, day = np.nonzero(people.shift[:, None] & (rng.random((count, days)) < 5 / 7))
    diary.work(person, 24 * day + shift_start[person, day // 7], people.workplace)

    rng = streams("guests")
    person, day = np.nonzero(rng.random((count, days)) < town.guest_evenings / 7)
    host = people.friends[person, rng.integers(0, FRIENDS, len(day))]
    diary.enter(person, 24 * day + rng.integers(17, 20, len(day)), 3, first_home + host)
    away = rng.random((count, days)) < town.partner_nights / 7
    person, day = np.nonzero(away & (people.partner >= 0)[:, None])
    diary.enter(person, 24 * day + 19, 12, first_home + people.partner[person])

    someone_home = np.logical_or.reduceat(diary.where == AT_HOME, people.first, axis=0)
    return _Places(diary.where, someone_home, first_cafe, first_home)


# ------------------------------------------------------------------------------------ network


class _Network:
    """Which address a visit comes from. Addresses are numbered; one block per network."""

    def __init__(
        self, town: Town, seed: int, devices: _Devices, places: _Places, streams: _Streams
    ) -> None:
        self.town, self.seed = town, seed
        self.names: list[str] = []
        self.line = _line_types(town, streams("lines"))
        self.lease_key, self.lease_address = self._leases(streams("addresses"))
        customers = int((devices.kind[: devices.in_homes] == PHONE).sum())
        customers += int((self.line == MOBILE).sum())
        self.per_mobile_network = max(
            1, round(customers / MOBILE_NETWORKS / town.phones_per_mobile_address)
        )
        self.first_mobile = self._block("mobile network", MOBILE_NETWORKS * self.per_mobile_network)
        self.first_workplace = self._block("workplace", places.first_cafe - 2)
        self.first_cafe = self._block("public Wi-Fi", places.first_home - places.first_cafe)
        self.vpn_exits = max(1, round(devices.uses_vpn.sum() / town.devices_per_vpn_exit))
        self.first_exit = self._block("VPN", self.vpn_exits)
        self.crawlers = round(town.crawlers * town.households / 1_000)
        self.first_crawler = self._block("data centre", self.crawlers)
        self.sim_cards = len(devices)  # routers with a SIM card are numbered after the devices

    def _block(self, name: str, size: int) -> int:
        first = len(self.names)
        self.names.extend([name] * size)
        return first

    def _leases(self, rng: np.random.Generator) -> tuple[Ints, Ints]:
        """The addresses of the fixed lines over time, sorted by home and start."""
        homes, starts, addresses = [], [], []
        for line in (DAILY, WEEKLY, LASTING):
            home = np.flatnonzero(self.line == line)
            pool = math.ceil(len(home) * (1 + self.town.spare_addresses)) + 1
            first = self._block("home", pool)
            changer, second = _address_changes(self.town, line, len(home), rng)
            holder, start, address = _hand_out(pool, len(home), changer, second, rng)
            homes.append(home[holder])
            starts.append(start)
            addresses.append(first + address)
        home = np.flatnonzero(self.line == SHARED)
        pool = max(1, round(len(home) / self.town.homes_per_shared_address))
        first = self._block("shared home line", pool)
        moves = rng.poisson(self.town.days / self.town.shared_address_days, len(home))
        holder = np.concatenate([np.arange(len(home)), np.repeat(np.arange(len(home)), moves)])
        homes.append(home[holder])
        moved = rng.integers(1, self.town.days * DAY, moves.sum())
        starts.append(np.concatenate([np.zeros(len(home), np.int64), moved]))
        addresses.append(first + rng.integers(0, pool, len(holder)))
        key = np.concatenate(homes) * self._span + np.concatenate(starts)
        order = np.argsort(key, kind="stable")
        return key[order], np.concatenate(addresses)[order]

    @property
    def _span(self) -> int:
        return (self.town.days + 1) * DAY

    def of_home(self, home: Ints, seconds: Ints) -> Ints:
        """The address a home has at a time."""
        lease = np.searchsorted(self.lease_key, home * self._span + seconds, side="right") - 1
        wired = self.line[home] != MOBILE
        address = self.of_sim_card(self.sim_cards + home, seconds)
        address[wired] = self.lease_address[lease[wired]]
        return address

    def of_sim_card(self, card: Ints, seconds: Ints) -> Ints:
        """A SIM card stays with one mobile network and changes its address every few hours."""
        network = _pick(self.seed, "mobile network", MOBILE_NETWORKS, card)
        hold = max(1, round(self.town.mobile_address_hours * HOUR))
        period = (seconds + _pick(self.seed, "mobile phase", hold, card)) // hold
        slot = _pick(self.seed, "mobile address", self.per_mobile_network, card, period)
        return self.first_mobile + network * self.per_mobile_network + slot

    def of_vpn(self, device: Ints, seconds: Ints) -> Ints:
        hold = max(1, round(self.town.vpn_exit_days * DAY))
        period = (seconds + _pick(self.seed, "vpn phase", hold, device)) // hold
        return self.first_exit + _pick(self.seed, "vpn exit", self.vpn_exits, device, period)


def _line_types(town: Town, rng: np.random.Generator) -> Ints:
    draws = rng.random((4, town.households))
    line = np.full(town.households, LASTING)
    left = 1.0
    shares = (town.mobile_only, town.shared_line, town.daily_change, town.weekly_change)
    undecided = np.ones(town.households, bool)
    for kind, (share, draw) in enumerate(zip(shares, draws, strict=True)):
        chosen = undecided & (draw * left < share)
        line[chosen] = kind
        undecided &= ~chosen
        left -= share
    return line


def _address_changes(
    town: Town, line: int, homes: int, rng: np.random.Generator
) -> tuple[Ints, Ints]:
    """When the homes on one type of line get a new address, as (home, second)."""
    restarts = rng.poisson(town.days / town.days_between_changes, homes)
    changer = [np.repeat(np.arange(homes), restarts)]
    second = [rng.integers(1, town.days * DAY, restarts.sum())]
    if line == DAILY:  # mostly between two and five at night, as the source describes
        night = rng.random(homes) < 0.8
        moment = np.where(
            night, rng.integers(2 * HOUR, 5 * HOUR, homes), rng.integers(0, DAY, homes)
        )
        changer.append(np.repeat(np.arange(homes), town.days))
        second.append((moment[:, None] + DAY * np.arange(town.days)).ravel())
    if line == WEEKLY:
        weeks = town.days // 7 + 1
        changer.append(np.repeat(np.arange(homes), weeks))
        second.append((rng.integers(0, WEEK, homes)[:, None] + WEEK * np.arange(weeks)).ravel())
    changers, seconds = np.concatenate(changer), np.concatenate(second)
    inside = seconds < town.days * DAY
    order = np.argsort(seconds[inside], kind="stable")
    return changers[inside][order], seconds[inside][order]


def _hand_out(
    pool: int, homes: int, changer: Ints, second: Ints, rng: np.random.Generator
) -> tuple[Ints, Ints, Ints]:
    """Play the provider: a home that changes takes a free address and releases its old one.

    No two homes hold the same address at the same time, but an address that was released today
    can serve another home tomorrow.
    """
    addresses = rng.permutation(pool)
    current = addresses[:homes].tolist()
    free = addresses[homes:].tolist()
    taken = []
    for home, choice in zip(changer.tolist(), rng.random(len(changer)).tolist(), strict=True):
        slot = int(choice * len(free))
        free[slot], current[home] = current[home], free[slot]
        taken.append(current[home])
    holder = np.concatenate([np.arange(homes), changer])
    start = np.concatenate([np.zeros(homes, np.int64), second])
    return holder, start, np.concatenate([addresses[:homes], np.array(taken, np.int64)])


# ------------------------------------------------------------------------------------- visits


@dataclass(frozen=True)
class _Visits:
    device: Ints  # crawlers have numbers below zero, a new one for every request
    seconds: Ints  # since the start
    address: Ints
    door: Ints  # the home whose line was used, or NOBODY's


def _join(*parts: _Visits) -> _Visits:
    return _Visits(
        np.concatenate([part.device for part in parts]),
        np.concatenate([part.seconds for part in parts]),
        np.concatenate([part.address for part in parts]),
        np.concatenate([part.door for part in parts]),
    )


def _visits_by_people(
    town: Town,
    people: _People,
    devices: _Devices,
    places: _Places,
    network: _Network,
    streams: _Streams,
) -> _Visits:
    rng = streams("visits")
    kinds = devices.kind[: devices.in_homes]
    rate = town.visits_per_day * np.array([kind.activity for kind in KINDS.values()])[kinds]
    count = rng.poisson(rate * devices.activity[: devices.in_homes] * town.days)
    device = np.repeat(np.arange(devices.in_homes), count)
    kind, owner, home = kinds[device], devices.owner[device], devices.home[device]
    hour = _hours(kind, rng.random(len(device)))
    hour += 24 * rng.integers(0, town.days, len(device))
    seconds = hour * HOUR + rng.integers(0, HOUR, len(device))

    shared = owner < 0  # a shared device is in use when somebody is at home
    place = np.where(shared & ~places.someone_home[home, hour], OUT, AT_HOME)
    place[~shared] = places.where[owner[~shared], hour[~shared]]
    at_home = place == AT_HOME
    at_work = (place > OUT) & (place < places.first_cafe)
    in_cafe = (place >= places.first_cafe) & (place < places.first_home)
    as_guest = place >= places.first_home

    draw = rng.random(len(device))
    works_on_wifi = streams("wifi at work").random(len(people.home)) < town.wifi_at_work
    with_partner = place - places.first_home == people.partner[owner]
    guest_wifi = np.where(with_partner, WIFI_AT_PARTNERS, town.wifi_as_guest)
    phone = kind == PHONE
    wifi = at_home & (draw < devices.wifi_at_home[device])
    wifi |= at_work & np.where(phone, works_on_wifi[owner], devices.travels[device])
    wifi |= phone & in_cafe & (draw < town.wifi_in_cafe)
    wifi |= phone & as_guest & (draw < guest_wifi)

    # Without Wi-Fi, phones use the mobile network and everything else is not used at all.
    address = network.of_sim_card(device, seconds)
    door = np.full(len(device), NOBODY, np.int64)
    door[wifi & at_home] = home[wifi & at_home]
    door[wifi & as_guest] = place[wifi & as_guest] - places.first_home
    in_a_home = door >= 0
    address[in_a_home] = network.of_home(door[in_a_home], seconds[in_a_home])
    at_work, in_cafe = at_work & wifi, in_cafe & wifi
    address[at_work] = network.first_workplace + place[at_work] - 2
    address[in_cafe] = network.first_cafe + place[in_cafe] - places.first_cafe
    hidden = devices.uses_vpn[device]
    address[hidden] = network.of_vpn(device[hidden], seconds[hidden])
    door[hidden] = NOBODY
    used = wifi | phone
    return _Visits(device[used], seconds[used], address[used], door[used])


def _hours(kind: Ints, draw: Floats) -> Ints:
    hour = np.empty(len(kind), np.int64)
    for index, profile in enumerate(KINDS.values()):
        cumulative = np.cumsum(profile.hours) / sum(profile.hours)
        mine = kind == index
        hour[mine] = np.searchsorted(cumulative, draw[mine], side="right")
    return hour


def _visits_by_office_computers(
    town: Town, devices: _Devices, network: _Network, streams: _Streams
) -> _Visits:
    rng = streams("office visits")
    offices = np.arange(devices.in_homes, devices.in_homes + devices.in_offices)
    workdays = np.flatnonzero(np.arange(town.days) % 7 < 5)
    rate = town.visits_per_day * KINDS["desktop"].activity * devices.activity[offices]
    device = np.repeat(offices, rng.poisson(rate * len(workdays)))
    day = workdays[rng.integers(0, max(len(workdays), 1), len(device))]
    seconds = day * DAY + rng.integers(8 * HOUR, 17 * HOUR, len(device))
    address = network.first_workplace + devices.workplace[device]
    return _Visits(device, seconds, address, np.full(len(device), NOBODY, np.int64))


def _visits_by_robots(
    town: Town, devices: _Devices, network: _Network, streams: _Streams
) -> _Visits:
    """Robots that keep their cookie and go out through a different home every time."""
    rng = streams("robots")
    robots = np.arange(devices.in_homes + devices.in_offices, len(devices))
    doors = np.flatnonzero(network.line != MOBILE)
    if not len(doors):
        robots = robots[:0]
    device = np.repeat(robots, rng.poisson(ROBOT_VISITS * town.days, len(robots)))
    seconds = rng.integers(0, town.days * DAY, len(device))
    door = doors[rng.integers(0, max(len(doors), 1), len(device))]
    return _Visits(device, seconds, network.of_home(door, seconds), door)


def _visits_by_crawlers(town: Town, network: _Network, streams: _Streams) -> _Visits:
    """Programs that keep no cookies: every request looks like a new device."""
    rng = streams("crawlers")
    crawler = np.repeat(
        np.arange(network.crawlers), rng.poisson(CRAWLER_REQUESTS * town.days, network.crawlers)
    )
    seconds = rng.integers(0, town.days * DAY, len(crawler))
    nobody = np.full(len(crawler), NOBODY, np.int64)
    return _Visits(-1 - np.arange(len(crawler)), seconds, network.first_crawler + crawler, nobody)


# ------------------------------------------------------------------------- cookies and tables


def _cookies(town: Town, devices: _Devices, visits: _Visits, streams: _Streams) -> Ints:
    """A number per cookie. Every browser has its own cookie, and a new one after each reset."""
    rng = streams("cookies")
    crawler = visits.device < 0
    device = np.where(crawler, 0, visits.device)
    second = devices.second_browser[device]
    second &= streams("second browser").random(len(device)) < VISITS_IN_SECOND_BROWSER
    browser = 2 * device + second
    resets = rng.poisson(np.repeat(devices.resets, 2) * town.days)
    owner = np.repeat(np.arange(len(resets)), resets)
    span = town.days * DAY
    key = np.sort(owner * span + rng.integers(0, span, len(owner)))
    # The browser's number plus all resets of earlier browsers plus its own resets so far: no two
    # cookies share this number.
    number = browser + np.searchsorted(key, browser * span + visits.seconds, side="right")
    return np.where(crawler, visits.device, number)


def _tables(
    seed: int, people: _People, devices: _Devices, network: _Network, log: _Visits, cookie: Ints
) -> Simulation:
    crawler = log.device < 0  # these numbers are no index into the devices
    known = np.where(crawler, 0, log.device)
    kind = np.where(crawler, DESKTOP, devices.kind[known])
    household = np.where(crawler, NOBODY, devices.home[known])
    device = np.where(crawler, NOBODY, log.device)
    _, first, cookie_index = np.unique(cookie, return_index=True, return_inverse=True)
    seen, address_index = np.unique(log.address, return_inverse=True)
    kinds = pl.Series(KIND_NAMES)
    cookie_names = _tokens(seed, "cookie", len(first))
    address_names = _tokens(seed, "address", len(network.names)).gather(seen)

    events = pl.DataFrame(
        {
            "time": pl.Series(log.seconds * 1_000).cast(pl.Duration("ms")) + START,
            "cookie": cookie_names.gather(cookie_index),
            "kind": kinds.gather(kind),
            "address": address_names.gather(address_index),
        }
    )
    cookies = pl.DataFrame(
        {
            "cookie": cookie_names,
            "kind": kinds.gather(kind[first]),
            "device": device[first],
            "household": household[first],
        }
    ).with_columns(pl.col("device", "household").replace(NOBODY, None))
    homes = pl.DataFrame(
        {
            "household": np.arange(len(people.first)),
            "people": np.bincount(people.home),
            "line": pl.Series(LINES).gather(network.line),
        }
    )
    addresses = pl.DataFrame(
        {"address": address_names, "network": pl.Series(network.names).gather(seen)}
    )
    through_home = pl.Series("through_home", log.door).replace(NOBODY, None)
    return Simulation(events, cookies, homes, addresses, through_home)


def _tokens(seed: int, name: str, count: int) -> pl.Series:
    """Names that say nothing about what they name. The mixing is a bijection: all differ."""
    return pl.Series([f"{token:016x}" for token in _mix(seed, name, np.arange(count)).tolist()])
