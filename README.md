# Which devices live in the same home?

[![CI](https://github.com/piotr-druzdzel/Graphs-for-Household-Devices/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Graphs-for-Household-Devices/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-257de0)

A web server sees a time, a cookie, a kind of device and an IP address. Devices behind one router share an address, so a graph of cookies and addresses should show who lives together. This project builds that graph, shows why the obvious rule fails, and measures a better one against a known truth.

**All data are simulated.** The log comes from a model town in this repository, where it is known who lives where. Real logs of this kind are [personal data](#privacy), and no real log says who shares a home.

![Two pictures of the same eight homes. Left: on a single day, the crowded addresses of mobile networks and of one office connect the devices of different homes. Right: after four weeks, five homes stand apart as separate groups. The other three stay without links: one is online through a mobile network, one sits behind a shared address, one has a single cookie.](images/homes.png)

## In short

- **The obvious rule finds one giant household.** Linking all cookies that used the same address on the same day puts 87% of them into a single group, because mobile networks, offices and VPNs give one address to many strangers.
- **Repeated meetings at quiet addresses reveal the homes.** Of the links that the full method makes, 95% are right, and it finds 63% of all true ones (F1 0.755). Knowing the address of every home at every moment would give 0.798.
- **One week of log is enough.** F1 reaches 0.76 after seven days, and more log does not raise it, because people delete their cookies.
- **A better log beats a better algorithm.** One true link in four is out of reach, because the home has no address of its own. If the server also logged the source port, F1 could rise to 0.88.
- **A million page views take less than half a second** on a laptop, because crowded addresses are dropped before any pair is formed.

## What the server sees

<!-- BEGIN generated:log -->
| time | cookie | kind | address |
| --- | --- | --- | --- |
| 2026-02-02 20:00:12 | `e65fa151e73af01f` | laptop | `6fe9dbda85d5467b` |
| 2026-02-02 20:00:23 | `fe9b994199f2115e` | laptop | `469bdbd15c8a9c5f` |
| 2026-02-02 20:00:24 | `00420554efb865cc` | phone | `4e9160bdb5117c65` |
| 2026-02-02 20:00:27 | `e65fa151e73af01f` | laptop | `6fe9dbda85d5467b` |
<!-- END generated:log -->

There are no names, no accounts and no places. The addresses are hashed, and the method only needs to know whether two of them are the same. One device can appear under several cookies, because people delete cookies and use a second browser. The method therefore links cookies, and the score counts pairs of cookies. *Precision* is the share of linked pairs that live in one home, *recall* is the share of true pairs that were linked, and F1 is the harmonic mean of the two. In this text a *home* is the truth and a *household* is a group that was found.

## No single step is enough

![Bar chart of F1 for each step from the obvious rule to the full method, for two other methods, and for the full method with source ports in the log. A dashed line marks the result if the address of every home were known.](images/steps.png)

Each blue bar adds one step to the bar above it. All settings were chosen on one town, and the chart shows the mean of ten other towns. The obvious rule finds 96% of the true pairs and is still useless, because it links nearly everybody with everybody. The first repair, leaving out crowded addresses, changes almost nothing on its own: guests and small offices still tie many homes into one chain.

Taking one step away from the full method shows what each of them is worth:

<!-- BEGIN generated:ablation -->
| Left out | F1 | Change | What goes wrong |
| --- | ---: | ---: | --- |
| nothing: the full method | 0.755 |  |  |
| the crowd limit | 0.070 | -0.685 | everybody in one mobile network looks like one home |
| groups: every good link counts on its own | 0.496 | -0.259 | one false link is enough to merge two homes |
| days: an address counts once in four weeks | 0.507 | -0.248 | an address that moves on to another home connects the two |
| the comparison with the days online | 0.611 | -0.144 | a few chance meetings are enough to link two busy strangers |
| the office rule | 0.748 | -0.008 | small offices look like homes |
<!-- END generated:ablation -->

In practice the crowd limit comes first. It is one line of code, nothing works without it, and it also keeps the computation small. Then come two ideas of nearly equal weight: judge groups instead of single links, and count days instead of addresses.

The grey bars are two rules for comparison. The first gives every cookie to the quiet address where it was on most days, without any graph. The second follows the recipe that [Malloy et al. (KDD 2017)](https://pages.cs.wisc.edu/~pb/kdd17_final.pdf) published for real logs. With the settings of the paper it reaches 0.401 here, and 0.571 after it was tuned on the same town as the method. This is no verdict on the logs it was made for.

## A found household is mostly right, but often incomplete

For the average cookie, 96% of its household is right, but only 68% of its home was found (precision and recall by the B-cubed measure). Of the homes with two or more cookies, 46% were found without any mistake. Large homes are harder, because every additional cookie is another one to miss. The table counts the same homes by the number of people.

<!-- BEGIN generated:home-size -->
| People | Homes per town | True pairs found | Homes found exactly |
| --- | ---: | ---: | ---: |
| 1 | 647 | 52% | 47% |
| 2 | 597 | 61% | 50% |
| 3 | 305 | 65% | 45% |
| 4 | 256 | 64% | 38% |
| 5 | 86 | 64% | 33% |
| 6 or more | 41 | 67% | 28% |
<!-- END generated:home-size -->

In practice, trust the links and not the gaps. When the method links two cookies, it is right in 95 of 100 cases. When it does not, that says little, because 37 of 100 true pairs stay unlinked. This is not good enough for a decision about a single home. Even the number of devices stays uncertain: homes that were found exactly have 8.4 cookies on average, from which the method counts 5.7 devices, but the truth is 4.6. Two browsers on one device look like two devices.

![Three small graphs. Seven devices of seven homes joined into one household by a VPN; two homes of a couple joined into one; two phones left out of their household because they were only seen in a mobile network.](images/failures.png)

False links have two main causes: 50% of them come from VPNs and 34% from visits to other homes. Most of the missing links were never visible in the log. Of all true pairs, 25% are missing because the home has no address of its own, 9% because a cookie was never seen at home, and only 4% because the two met too rarely.

## One week of log is enough

![Line chart of F1 against the days of log from 1 to 56. The full method rises to 0.76 after one week and then stays about level, two simpler methods get worse with more log, and a dashed line shows that the full method would keep rising if nobody deleted cookies.](images/days.png)

The settings are always the ones that were chosen on four weeks of log. On the first day the simple favourite-address rule is even better than the full method (0.645 against 0.619): nobody has met twice yet, and before the first weekend a busy home can look like an office. After a week the method is as good as it gets. More log makes its links safer: precision grows from 0.87 on the first day to 0.96 after eight weeks. But recall falls from 0.65 after one week to 0.60, because ever more cookies are deleted, and an old cookie never meets its successor. If nobody deleted cookies, F1 would keep growing and level off at 0.81.

The simple rule has another problem: addresses move on to other homes, and its precision falls from 0.85 to 0.59. In practice, take one to three full weeks of log, so that weekends are in it, and repeat the analysis instead of collecting more.

## Homes without an address of their own cost most

![Bar chart of the F1 points gained when one disturbance is removed from the town. Homes online through a mobile network and home lines that share an address lead, public Wi-Fi is last.](images/disturbances.png)

The chart removes one disturbance at a time from the same ten towns. Two of them cost most: homes that are online through a mobile network, and home lines behind a carrier-grade NAT, where a provider puts dozens of homes behind one address. Some usual suspects hardly matter. Home addresses that change cost only 0.4 points, because the method counts who met, not where. Offices and public Wi-Fi cost even less.

What cannot be computed can be logged:

<!-- BEGIN generated:signals -->
| What the server also knows | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| nothing, only this log | 0.950 | 0.627 | 0.755 |
| the type of network behind every address | 0.982 | 0.626 | 0.764 |
| the source port, where carriers give every customer a fixed block of ports | 0.960 | 0.814 | 0.881 |
<!-- END generated:signals -->

A provider can give every customer a fixed block of ports ([RFC 7422](https://www.rfc-editor.org/rfc/rfc7422)), and servers are advised to log the source port of every request ([RFC 6302](https://www.rfc-editor.org/rfc/rfc6302)). Together this would tell homes behind one address apart. The table shows the best case, in which every provider does so and the server knows the size of the blocks. A list of network types is easier to get. It removes false links, but it cannot find new ones.

## The ranking holds in other towns, the level does not

The simulator and the method have the same author, so the method could fit its own world only. Two checks address this.

![Dot plot of F1 in 40 towns with random assumptions. The full method is above both other methods in every town.](images/random-towns.png)

First, 40 towns were drawn in which 34 assumptions change at once, within wide ranges. The settings of the method stayed as they were. Its F1 runs from 0.42 to 0.86, and it is better than both other methods in all 40 towns, in the closest case by 0.008. Changed one at a time, these assumptions move the result most:

<!-- BEGIN generated:assumptions -->
| Assumption | Value | Tried | F1 changes by |
| --- | ---: | ---: | ---: |
| share of homes on a fixed line behind a carrier-grade NAT | 10% | 0% to 40% | +0.065 to -0.210 |
| visits a device pays to the site on an average day | 2 | 0.5 to 5 | -0.120 to +0.015 |
| share of homes online through a mobile network only | 14% | 2% to 30% | +0.079 to -0.097 |
| share of phones and computers that always use a VPN | 3% | 0% to 12% | +0.029 to -0.082 |
| share of a phone's visits at home that use the home Wi-Fi | 85% | 55% to 98% | -0.073 to +0.012 |
<!-- END generated:assumptions -->

Second, the town was compared with measurements on real homes:

<!-- BEGIN generated:realism -->
| What | Source | Used to set up the town | Town | Measured |
| --- | --- | --- | ---: | ---: |
| page views of phones that use Wi-Fi | Ofcom, 2020 | yes | 62% | 65% |
| cookies per device in a month | comScore, 2007 | yes | 2.3 | 2.5 |
| computers with one address in a month | comScore, 2007 | no | 32% | 37% |
| computers with more than 25 addresses in a month | comScore, 2007 | no | 2% | 14% |
| addresses per computer in a month | comScore, 2007 | no | 5.3 | 10.5 |
| homes matched by the published recipe | KDD 2017 | no | 87% | 91% |
| precision of the published recipe, per home | KDD 2017 | no | 90% | 91% |
| recall of the published recipe, per home | KDD 2017 | no | 98% | 84% |
<!-- END generated:realism -->

The published recipe matches a home if more than half of the household is right and more than half of the home was found. Its precision and recall are means over the matched homes. By this yardstick the town is realistic in precision and too easy in recall: the recipe finds nearly every cookie of a home here, but only 84% in the panel of its authors. Real computers also move between twice as many addresses. Expect a lower recall on a real log.

## A million page views in less than half a second

![Two charts. Left: the number of meetings to count for logs of 0.2 to 10.6 million page views, with and without the crowd limit. Right: the time from file to households for the same logs, with the peak memory, and one point far above the line for the million page views without the limit.](images/scale.png)

The danger is the square: one address with 494 cookies on one day holds 121,771 pairs. The crowd limit drops such addresses before any pair is formed. That removes 97% of all meetings and lets the work grow in step with the log. Without the limit, the log of a million page views takes more than ten times as long. The log is read once and reduced to one row per cookie, address and day, and every later step works on that small table. On a laptop (Apple M5 Pro, four threads), 10.6 million page views take less than three seconds and less than 2 GB of memory.

## How it works

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "minNodeWidth": 50, "rankSpacing": 30, "nodeSpacing": 30, "diagramPadding": 10}}}%%
flowchart LR
    log["Log of a<br/>simulated town<br/>time, cookie,<br/>kind, address"] --> days["1. Days<br/>who was where<br/>on which day"]
    days --> quiet["2. Quiet places<br/>no crowds,<br/>no offices"]
    quiet --> evidence["3. Evidence<br/>days met against<br/>days expected"]
    evidence --> groups["4. Households<br/>most evidence<br/>inside the groups"]
    groups --> devices["5. Devices<br/>old and new<br/>cookie joined"]
    groups --> score["Precision,<br/>recall, F1"]
    truth["Truth<br/>who lives where"] --> score
    devices & score ~~~ pad["...................."]:::pad
    classDef pad fill:none,stroke:none,color:transparent
```

| Step | What is done | Why |
| --- | --- | --- |
| 1. Days | Page views become "this cookie was at this address on this day". | A long visit says no more than a short one, and addresses may change overnight. |
| 2. Quiet places | An address with more than 14 cookies on a day is left out for that day. An address with ten page views or more is an office if less than 40% of them fall in the evening, at night or on weekends. | Homes are small, and people are at home in their free time. |
| 3. Evidence | For every pair that met: days met minus 0.2 times the days on which both should have been online. | A TV that is used twice a month and a phone that is used daily are judged by the same standard. |
| 4. Households | Of all possible groupings, take the one with the most evidence inside its groups. Pairs that never met count with their negative evidence. | One false link between two homes is outvoted by all the pairs that never met. |
| 5. Devices | A cookie that appears after another one of the same household and kind has ended is the same device. | People delete cookies. |

An example for step 3: of 28 days, a phone was online on 14 and a laptop on 10. They should have been online together on 14 × 10 / 28 = 5 days. If they met on 4 days, the evidence is 4 - 0.2 × 5 = 3. If they never met, it is -1. In words, two devices speak for one home if they met on more than a fifth of the days on which both should have been online.

Step 4 is a search with the [Leiden algorithm](https://arxiv.org/abs/1810.08473) in [igraph](https://igraph.org). It maximises the [constant Potts model](https://arxiv.org/abs/1104.3083). Unlike modularity, this measure looks only at the pairs inside a group, so the answer for one home does not depend on the size of the town. The search starts at random and does not promise the best grouping, but that matters little: 20 starts on the same town gave F1 values from 0.754 to 0.755.

The numbers 14, 40% and 0.2 were chosen on one simulated town, by one rule for all methods: among the settings within 0.005 of the best F1, take the one that finds most homes exactly. These ideas were measured in the same way and left out:

<!-- BEGIN generated:ideas -->
| Idea | F1 | Change | Homes found exactly | Verdict |
| --- | ---: | ---: | ---: | --- |
| let a meeting count less when more cookies are present | 0.762 | +0.007 | 44.4% | gains a little, but finds fewer homes exactly |
| join old and new cookies first, then look for households again | 0.757 | +0.001 | 45.6% | too little for a second pass |
| use crowded addresses if two devices move between them together | 0.754 | -0.001 | 45.7% | pays off in large towns only, see below |
| modularity, the usual measure for groups in a graph | 0.733 | -0.022 | 25.4% | worse: it compares with the whole graph instead of the days of a pair |
<!-- END generated:ideas -->

Crowded addresses are not worthless everywhere. In a town of 10,000 homes a provider has more shared addresses to choose from, and following devices from one crowded address to the next lifts F1 from 0.760 to 0.774, with settings made for this size. The same settings do harm in a town of 2,000 homes (0.605 instead of 0.757), so the rule would have to know how many addresses a provider shares.

## Use it

<!-- BEGIN generated:session -->
```console
$ uv run samehome simulate data/town
2,000 homes over 28 days, seed 2
1,436,349 page views, 23,189 cookies, 2,074 addresses
log: data/town/events.parquet   truth: cookies, homes, addresses

$ uv run samehome link data/town/events.parquet data/found --graph
23,189 cookies, linked in 0.20 s
places (an address on one day): 34,409 used, 7,737 with one cookie, 1,046 too crowded, 2,702 in offices
86,137 pairs of cookies met
1,559 households with 14,886 cookies on 9,166 devices
8,303 cookies stay alone

$ uv run samehome evaluate data/found data/town
                          precision  recall     F1
pairs of cookies              0.941   0.617  0.745
average cookie (B-cubed)      0.961   0.669  0.789
homes found exactly           43.6%

people   homes   pairs found   found exactly
     1     672         53.1%           46.9%
     2     591         63.2%           46.5%
     3     296         63.2%           42.9%
     4     259         61.8%           33.6%
     5      92         69.1%           37.0%
     6      39         52.4%           28.2%
```
<!-- END generated:session -->

`link` reads a Parquet or CSV file with the columns `time` (local time), `cookie`, `kind` and `address`. It writes `cookies` (household and device of every cookie), `pairs` (days met, days expected and evidence of every pair that met at a quiet address) and, with `--graph`, the graph as GraphML, which tools like Gephi and Cytoscape can open. The same in Python:

```python
import polars as pl
from samehome import link

found = link(pl.scan_parquet("data/town/events.parquet"))
print(found.cookies)
print(found.pairs)
```

## Privacy

Such a log is personal data, also when it holds no names. The GDPR lists IP addresses and cookies among the identifiers that can be used to recognise people ([recital 30](https://gdpr-info.eu/recitals/no-30/)). Hashing an address does not change that, because the hash still points to one line ([FTC, 2024](https://www.ftc.gov/policy/advocacy-research/tech-at-ftc/2024/07/no-hashing-still-doesnt-make-your-data-anonymous)). In the EU, the consent rule of the ePrivacy Directive can apply even to tracking by IP address alone ([EDPB guidelines 2/2023, section 3.3](https://www.edpb.europa.eu/system/files/2024-10/edpb_guidelines_202302_technical_scope_art_53_eprivacydirective_v2_en_0.pdf)).

A household graph goes further than the log. It says who lives together and who stays overnight, also about people who never agreed to anything. This is why the project works with simulated people only. Whoever wants to use the method on real visitors needs a legal basis first, usually their consent.

## Limits

- **Simulated data show how a method behaves, not how good it will be.** They show which step matters, what breaks it and how the results shift with the assumptions. They cannot give the F1 of a real log.
- **Some assumptions are guesses.** Of the 43 settings of the town, 26 rest at least in part on a public source and 15 are guesses. The other two are its size and the length of the log. Some sources are old: the numbers on deleted cookies are from 2007. [docs/assumptions.md](docs/assumptions.md) lists every setting with its reason, its source and the range that was tried.
- **The intervals cover chance, not error.** They say how much the result varies between towns with the same assumptions.
- **One site, visited often.** A device pays two visits a day on average. With a quarter of that, F1 falls by 0.12.
- **IPv4 only.** With IPv6 a home usually has a prefix of its own, which would solve the problem of shared addresses, but each device changes its address within the prefix. The method would have to compare prefixes, and this was not simulated.
- **A closed town.** All people who visit the site live there. A real site also has visitors who come once and never again.
- **Clean fields.** The kind of device is always right and the times are local. A real log has misleading browser names and needs the time zone of the visitor.

## Run it

You need [uv](https://docs.astral.sh/uv/) and make.

```bash
git clone https://github.com/piotr-druzdzel/Graphs-for-Household-Devices.git
cd Graphs-for-Household-Devices
make setup     # install the locked dependencies
make demo      # simulate a town, find its households, compare them with the truth
make ci        # lint, type check and tests
make results   # repeat every experiment, redraw the pictures, refill the tables (several minutes)
```

Every random number has a fixed seed, so repeating the experiments gives the same numbers, except for the times.

## Project structure

```text
src/samehome/        the package
  town.py              every assumption with its reason, source and range
  simulation.py        the town: people, devices, routines, networks, cookies
  linking.py           the method, step by step
  baselines.py         the simpler rules and the published recipe
  metrics.py           pairs, B-cubed, homes found exactly
  files.py, cli.py     Parquet, CSV, GraphML and the command line
experiments/         tuning, comparison, conditions, realism, scale, pictures, README tables
results/             what the experiments measured, as JSON
images/              the pictures of this page, drawn from results/ and from one town
docs/assumptions.md  the assumptions, generated from town.py
tests/               unit tests, property tests, and a check of every number on this page
```

## License

[MIT](LICENSE). The licence covers the code, the documentation, the pictures and the simulated data. It does not cover the publications and statistics that are cited as sources.
