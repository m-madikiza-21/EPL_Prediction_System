"""Team-name normalisation, stadium coordinates and ClubElo names.

Canonical names follow football-data.co.uk (e.g. 'Man City', "Nott'm Forest").
Every other source (Understat, API-Football, ClubElo) is mapped onto these.
"""
import logging
import re

log = logging.getLogger(__name__)

CANONICAL = [
    "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton", "Burnley",
    "Chelsea", "Coventry", "Crystal Palace", "Everton", "Fulham", "Hull", "Ipswich", "Leeds",
    "Leicester", "Liverpool", "Luton", "Man City", "Man United", "Newcastle",
    "Norwich", "Nott'm Forest", "Sheffield United", "Southampton", "Sunderland",
    "Tottenham", "Watford", "West Brom", "West Ham", "Wolves",
]

_EXTRA_ALIASES = {
    "Man City": ["Manchester City", "ManCity"],
    "Man United": ["Manchester United", "Manchester Utd", "Man Utd", "ManUnited"],
    "Nott'm Forest": ["Nottingham Forest", "Nottm Forest", "Forest"],
    "Newcastle": ["Newcastle United"],
    "Tottenham": ["Tottenham Hotspur", "Spurs"],
    "Wolves": ["Wolverhampton Wanderers", "Wolverhampton"],
    "West Ham": ["West Ham United"],
    "Brighton": ["Brighton & Hove Albion", "Brighton and Hove Albion"],
    "Leeds": ["Leeds United"],
    "Leicester": ["Leicester City"],
    "Sheffield United": ["Sheffield Utd"],
    "Luton": ["Luton Town"],
    "Bournemouth": ["AFC Bournemouth"],
    "Norwich": ["Norwich City"],
    "Ipswich": ["Ipswich Town"],
    "Coventry": ["Coventry City"],
    "West Brom": ["West Bromwich Albion"],
    "Crystal Palace": ["C Palace"],
    "Hull": ["Hull City"],
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


_ALIAS: dict[str, str] = {}
for _c in CANONICAL:
    _ALIAS[_norm(_c)] = _c
for _c, _alts in _EXTRA_ALIASES.items():
    for _a in _alts:
        _ALIAS[_norm(_a)] = _c

_warned: set[str] = set()


def canon(name: str | None) -> str | None:
    """Return the canonical team name; unknown names are returned unchanged (with one warning)."""
    if name is None:
        return None
    name = str(name).strip()
    hit = _ALIAS.get(_norm(name))
    if hit:
        return hit
    if name not in _warned:
        _warned.add(name)
        log.warning("Unknown team name %r - add it to epl/teams.py", name)
    return name


def make_match_id(season: str, home: str, away: str) -> str:
    """Each pairing happens once per season at a given ground, so this is unique and stable."""
    return f"{season}|{home}|{away}"


# Approximate coordinates (hourly weather does not need pin-point accuracy).
# Clubs not listed here are skipped by the weather step with a warning - just add a line.
STADIUMS = {
    "Arsenal": ("Emirates Stadium", 51.5549, -0.1084),
    "Aston Villa": ("Villa Park", 52.5092, -1.8848),
    "Bournemouth": ("Vitality Stadium", 50.7352, -1.8383),
    "Brentford": ("Gtech Community Stadium", 51.4907, -0.2886),
    "Brighton": ("Amex Stadium", 50.8616, -0.0837),
    "Burnley": ("Turf Moor", 53.7890, -2.2302),
    "Chelsea": ("Stamford Bridge", 51.4817, -0.1910),
    "Coventry": ("Coventry Building Society Arena", 52.4481, -1.4958),
    "Crystal Palace": ("Selhurst Park", 51.3983, -0.0855),
    "Everton": ("Hill Dickinson Stadium", 53.4258, -3.0040),
    "Fulham": ("Craven Cottage", 51.4749, -0.2217),
    "Hull": ("MKM Stadium", 53.7461, -0.3675),
    "Ipswich": ("Portman Road", 52.0550, 1.1450),
    "Leeds": ("Elland Road", 53.7778, -1.5722),
    "Leicester": ("King Power Stadium", 52.6203, -1.1422),
    "Liverpool": ("Anfield", 53.4308, -2.9608),
    "Luton": ("Kenilworth Road", 51.8842, -0.4316),
    "Man City": ("Etihad Stadium", 53.4831, -2.2004),
    "Man United": ("Old Trafford", 53.4631, -2.2913),
    "Newcastle": ("St James' Park", 54.9756, -1.6217),
    "Norwich": ("Carrow Road", 52.6222, 1.3092),
    "Nott'm Forest": ("City Ground", 52.9400, -1.1328),
    "Sheffield United": ("Bramall Lane", 53.3703, -1.4709),
    "Southampton": ("St Mary's Stadium", 50.9058, -1.3914),
    "Sunderland": ("Stadium of Light", 54.9146, -1.3883),
    "Tottenham": ("Tottenham Hotspur Stadium", 51.6043, -0.0662),
    "Watford": ("Vicarage Road", 51.6500, -0.4016),
    "West Brom": ("The Hawthorns", 52.5090, -1.9640),
    "West Ham": ("London Stadium", 51.5387, -0.0166),
    "Wolves": ("Molineux", 52.5902, -2.1306),
}

# ClubElo URL names (http://api.clubelo.com/<name>). Verify on first run: an empty result is logged.
CLUBELO_NAMES = {
    "Arsenal": "Arsenal", "Aston Villa": "AstonVilla", "Bournemouth": "Bournemouth",
    "Brentford": "Brentford", "Brighton": "Brighton", "Burnley": "Burnley",
    "Chelsea": "Chelsea", "Coventry": "Coventry", "Crystal Palace": "CrystalPalace",
    "Everton": "Everton", "Fulham": "Fulham", "Hull": "Hull", "Ipswich": "Ipswich", "Leeds": "Leeds",
    "Leicester": "Leicester", "Liverpool": "Liverpool", "Luton": "Luton",
    "Man City": "ManCity", "Man United": "ManUnited", "Newcastle": "Newcastle",
    "Norwich": "Norwich", "Nott'm Forest": "Forest", "Sheffield United": "SheffieldUnited",
    "Southampton": "Southampton", "Sunderland": "Sunderland", "Tottenham": "Tottenham",
    "Watford": "Watford", "West Brom": "WestBrom", "West Ham": "WestHam", "Wolves": "Wolves",
}
