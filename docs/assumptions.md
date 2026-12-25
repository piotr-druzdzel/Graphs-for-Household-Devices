# The assumptions behind the simulated town

This page is generated from [`src/samehome/town.py`](../src/samehome/town.py) by `experiments/document.py`. *Tried* is the range from which the sensitivity check in `experiments/conditions.py` draws. The word assumption in the last column means that the value is a guess without a public source.

## People

| Setting | Value | Tried | Meaning | Why |
| --- | --- | --- | --- | --- |
| `households` | 2,000 |  | homes in the town | large enough for stable shares, small enough to repeat |
| `days` | 28 |  | days of log | four whole weeks; the results vary it |
| `household_size` | 35.6%, 30.2%, 15.4%, 12.7%, 4.2%, 1.9% |  | share of homes with 1, 2, 3, 4, 5 and 6 people | the last class of the source is 6 or more [1] |
| `employed` | 56% | 40% to 75% | share of adults with a job | 71.0% of people aged 15 to 64, who are 63.7% of the population; adults are 80.3% [4] |
| `home_office_always` | 8.8% | 2% to 30% | share of workers who work at home every day | 'usually' in the source [5] |
| `home_office_sometimes` | 14.2% | 5% to 40% | share of workers who work at home two days a week | 'sometimes' in the source; two days is an assumption [5] |
| `shift_work` | 17.4% | 0% to 40% | share of workers on changing early, late and night shifts | they break the rule that people are at home in the evening [6] |
| `partner_elsewhere` | 9% | 0% to 18% | share of adults whose partner lives in another home | close to ten percent in Western Europe, around five in the East [15] |
| `partner_nights` | 2.5 | 1 to 4.5 | nights a week spent at the partner's home | assumption |

## Devices

| Setting | Value | Tried | Meaning | Why |
| --- | --- | --- | --- | --- |
| `phone` | 90% |  | share of people with a phone | 90% go online with one [2] |
| `laptop` | 56% |  | share of people with a laptop | 56% go online with one [2] |
| `tablet` | 31% |  | share of people with a tablet | 31% go online with one [2] |
| `desktop` | 31% |  | share of homes with a desktop computer | 31% use one [2] |
| `tv` | 39% |  | share of homes with a connected TV or console | 39% go online with a TV, console or similar device [2] |
| `visits_per_day` | 2 | 0.5 to 5 | visits a device pays to the site on an average day | assumption: a popular site; single devices vary widely around it |

## Home lines

| Setting | Value | Tried | Meaning | Why |
| --- | --- | --- | --- | --- |
| `mobile_only` | 14% | 2% to 30% | share of homes online through a mobile network only | 90.2% of homes have broadband, 77.8% have fixed broadband [3] |
| `shared_line` | 10% | 0% to 40% | share of homes on a fixed line behind a carrier-grade NAT | 17-18% of the networks that serve homes use it, mostly for a part of their customers [9] |
| `homes_per_shared_address` | 64 | 16 to 512 | homes behind one shared address | the number for blocks of 1,024 ports; operators in Belgium agreed on at most 16 [9] [10] |
| `shared_address_days` | 3 | 1 to 28 | days until such a home moves to another shared address | the NAT keeps a customer on one address while connections are open; the time is assumed [11] |
| `daily_change` | 15% | 0% to 60% | share of homes that get a new address every 24 hours | 8.5% of the probes with dynamic addresses worldwide, most lines in Germany [8] |
| `weekly_change` | 5% | 0% to 20% | share of homes that get a new address every week | 5.4% of the probes with dynamic addresses [8] |
| `days_between_changes` | 45 | 14 to 180 | days between address changes on the other lines | after outages and restarts; the source finds weeks to months, the mean is assumed [8] |
| `spare_addresses` | 0.25 | 0.05 to 1 | free addresses per customer in a provider's pool | assumption: decides how soon a released address serves another home |

## Mobile networks

| Setting | Value | Tried | Meaning | Why |
| --- | --- | --- | --- | --- |
| `phones_per_mobile_address` | 150 | 30 to 1,000 | customers behind one address of a mobile network | 'hundreds/thousands of subscribers' behind one address [10] |
| `mobile_address_hours` | 6 | 1 to 48 | hours a phone keeps its mobile address | assumption: until the connection is set up again |
| `wifi_at_home` | 85% | 55% to 98% | share of a phone's visits at home that use the home Wi-Fi | chosen so that phones are on Wi-Fi about 65% of the time overall [12] |

## Away from home

| Setting | Value | Tried | Meaning | Why |
| --- | --- | --- | --- | --- |
| `workplace_size` | 29.6%, 18.6%, 15.3%, 36.5% |  | share of workers in workplaces of 1-9, 10-49, 50-249 and 250 or more people | a small office looks like a home [7] |
| `wifi_at_work` | 50% | 10% to 90% | share of workers whose phone uses the network of the workplace | assumption |
| `laptop_to_work` | 40% | 10% to 80% | share of workers' laptops that travel to work | assumption |
| `office_computers` | 0.2 | 0 to 0.6 | office computers per worker, which belong to no home | assumption |
| `cafes` | 2 | 0.5 to 8 | places with public Wi-Fi per 1,000 homes | assumption |
| `cafe_visits` | 1 | 0.2 to 3 | visits to such a place per person and week | assumption |
| `wifi_in_cafe` | 30% | 10% to 80% | share of these visits with the public Wi-Fi in use | assumption |
| `guest_evenings` | 0.7 | 0.2 to 2 | evenings a week as a guest in one of three homes | assumption |
| `wifi_as_guest` | 60% | 20% to 95% | share of guests' visits over the host's Wi-Fi | assumption |

## Cookies and VPN

| Setting | Value | Tried | Meaning | Why |
| --- | --- | --- | --- | --- |
| `vpn` | 3% | 0% to 12% | share of phones and computers that always use a VPN | 0.65 to 1.4 million daily users of VPN apps in the UK in 2025, 1-2% of the people [13] |
| `devices_per_vpn_exit` | 8 | 2 to 40 | devices of the town behind one VPN address | assumption: few enough to look like a home |
| `vpn_exit_days` | 7 | 1 to 28 | days until a VPN picks another address | assumption |
| `serial_deleters` | 7.1% | 0% to 25% | share of personal devices that delete their cookies again and again | 7.1% of home computers had four or more resets in a month, 11.5 on average [14] |
| `cookie_resets` | 0.3 | 0 to 1.5 | cookie resets per month on the other personal devices | leaves 69% of devices without a reset, as measured [14] |
| `second_browser` | 30% | 0% to 60% | share of personal devices with a second browser, which has a cookie of its own | computers without a reset still showed 1.5 cookies on average, from several browsers or accounts; that it gets 30% of the visits is assumed [14] |

## Automated clients

| Setting | Value | Tried | Meaning | Why |
| --- | --- | --- | --- | --- |
| `crawlers` | 2 | 0 to 10 | crawlers per 1,000 homes that keep no cookies: each request looks like a new device | assumption |
| `proxy_robots` | 1 | 0 to 5 | robots per 1,000 homes that keep a cookie and surf through other people's home lines | a trade with six million addresses, most of them homes; the number per town is assumed [16] |

## Sources

1. Eurostat, distribution of households by size (`ilc_lvph03`), EU-27, 2025
2. Eurostat, individuals by device used to access the internet (`isoc_ci_dev_i`), EU-27, 2025
3. Eurostat, households by type of internet connection (`isoc_ci_it_h`), EU-27, 2021
4. Eurostat, employment rate (`lfsi_emp_a`) and population by age (`demo_pjanind`), EU-27, 2025
5. Eurostat, employed persons working from home (`lfsa_ehomp`), EU-27, 2025
6. Eurostat, employees working shifts (`lfsa_ewpshi`), EU-27, 2025
7. Eurostat, enterprise statistics by size class (`sbs_sc_ovw`), EU-27, 2024; the class 50-249 is the total minus the other classes
8. [Padmanabhan et al., Reasons Dynamic Addresses Change, IMC 2016](https://thunderping.cs.umd.edu/papers/imc16-addresses.pdf)
9. [Richter et al., A Multi-perspective Analysis of Carrier-Grade NAT Deployment, IMC 2016](https://arxiv.org/abs/1605.05606)
10. [Europol EC3, Carrier Grade NAT and crime attribution online, RIPE 74, 2017](https://ripe74.ripe.net/presentations/125-CGN-presentation-Greg-Mounier-EC3-RIPE-74-Budapest.pdf)
11. [RFC 6888, Common Requirements for Carrier-Grade NATs](https://www.rfc-editor.org/rfc/rfc6888)
12. Ofcom, Mobile Matters 2020, as reported by [ISPreview](https://www.ispreview.co.uk/index.php/2020/10/ofcom-reveals-key-uk-mobile-network-and-wifi-usage-trends.html)
13. Ofcom, Online Nation 2025, as reported by [ISPreview](https://www.ispreview.co.uk/index.php/2025/12/ofcom-finds-uk-adults-now-spend-over-4-5-hours-online-each-day.html)
14. [comScore, The Impact of Cookie Deletion on Site-Server and Ad-Server Metrics, 2007](https://www.askapache.com/s/s.askapache.net/pdf/cookie_deletion_white_paper.pdf)
15. [Liefbroer, Poortman and Seltzer, Demographic Research 32(8), 2015](https://www.demographic-research.org/volumes/vol32/8/32-8.pdf)
16. [Mi et al., Resident Evil: Understanding Residential IP Proxy as a Dark Service, IEEE S&P 2019](https://cse.buffalo.edu/faculty/xmi/publication/resi_sp/)
