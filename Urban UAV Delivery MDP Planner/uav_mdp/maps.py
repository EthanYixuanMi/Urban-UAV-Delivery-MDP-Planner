"""
Urban airspace grid maps for the UAV Delivery MDP Planner.

Cell Legend:
    '.' : Calm urban corridor (low wind noise)
    'W' : Wind canyon / turbulent gust corridor (high wind noise)
    'B' : Skyscraper / no-fly building obstacle (impassable; bounce back)
    'X' : Hazard / high-voltage power corridor / storm cell (terminal penalty)
    'S' : Dispatch depot / start state (calm airspace)
    'G' : Hospital / customer helipad (terminal goal reward)
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

Coord = Tuple[int, int]  # (row, col), row 0 is North, col 0 is West


@dataclass(frozen=True)
class GridMap:
    map_id: str
    name: str
    subtitle: str
    description: str
    rows: int
    cols: int
    grid: Tuple[str, ...]
    start: Coord
    goals: Tuple[Coord, ...]
    hazards: Tuple[Coord, ...]
    buildings: Tuple[Coord, ...]
    wind_cells: Tuple[Coord, ...]
    walkthrough_state: Coord
    landmarks: Tuple[Dict[str, object], ...]

    def cell_type(self, r: int, c: int) -> str:
        return self.grid[r][c]

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_passable(self, r: int, c: int) -> bool:
        return self.in_bounds(r, c) and self.grid[r][c] != "B"

    def is_terminal(self, state: Coord) -> bool:
        return self.grid[state[0]][state[1]] in ("G", "X")

    def to_dict(self) -> Dict[str, object]:
        return {
            "map_id": self.map_id,
            "name": self.name,
            "subtitle": self.subtitle,
            "description": self.description,
            "rows": self.rows,
            "cols": self.cols,
            "grid": list(self.grid),
            "start": list(self.start),
            "goals": [list(g) for g in self.goals],
            "hazards": [list(h) for h in self.hazards],
            "buildings": [list(b) for b in self.buildings],
            "wind_cells": [list(w) for w in self.wind_cells],
            "walkthrough_state": list(self.walkthrough_state),
            "landmarks": list(self.landmarks),
        }


def _build_map(
    map_id: str,
    name: str,
    subtitle: str,
    description: str,
    layout: List[str],
    walkthrough_state: Coord,
    landmarks: List[Dict[str, object]],
) -> GridMap:
    rows = len(layout)
    cols = len(layout[0])
    start = None
    goals: List[Coord] = []
    hazards: List[Coord] = []
    buildings: List[Coord] = []
    wind_cells: List[Coord] = []

    for r, row_str in enumerate(layout):
        assert len(row_str) == cols, f"Row {r} length mismatch in {map_id}"
        for c, ch in enumerate(row_str):
            if ch == "S":
                start = (r, c)
            elif ch == "G":
                goals.append((r, c))
            elif ch == "X":
                hazards.append((r, c))
            elif ch == "B":
                buildings.append((r, c))
            elif ch == "W":
                wind_cells.append((r, c))
            elif ch != ".":
                raise ValueError(f"Unknown cell symbol '{ch}' at ({r},{c})")

    if start is None or not goals:
        raise ValueError(f"Map {map_id} must define start 'S' and at least one goal 'G'")

    return GridMap(
        map_id=map_id,
        name=name,
        subtitle=subtitle,
        description=description,
        rows=rows,
        cols=cols,
        grid=tuple(layout),
        start=start,
        goals=tuple(goals),
        hazards=tuple(hazards),
        buildings=tuple(buildings),
        wind_cells=tuple(wind_cells),
        walkthrough_state=walkthrough_state,
        landmarks=tuple(landmarks),
    )


PRESET_MAPS: Dict[str, GridMap] = {
    "downtown_canyon": _build_map(
        map_id="downtown_canyon",
        name="Downtown Wind Canyon",
        subtitle="Shortcut Risk vs. Riverfront Safe Corridor",
        description=(
            "A medical UAV departs Harbor Depot (5,1) for Central Med Helipad (2,8). "
            "The direct 10-step Downtown Wind Canyon cuts right past high-voltage power lines "
            "with 40% crosswind turbulence, while the sheltered 16-step Riverfront Corridor "
            "adds 6 steps of battery cost but virtually eliminates crash risk."
        ),
        layout=[
            "..........",  # Row 0: Northern Riverfront Safe Corridor (Calm)
            ".BBBBBB...",  # Row 1: Midtown North Skyline Towers
            "...BBBB.G.",  # Row 2: Central Med Helipad at (2,8)
            "..WWWWWW..",  # Row 3: High-Rise Wind Canyon (cols 2..7)
            "...BXXXB..",  # Row 4: High-Voltage Power Lines at (4,4),(4,5),(4,6)
            ".S.BBBBB..",  # Row 5: Harbor Dispatch Hub at (5,1); South Financial Towers
            "...BBBBB..",  # Row 6: Southern Waterfront Blocks
        ],
        walkthrough_state=(3, 4),
        landmarks=[
            {"label": "Riverfront Safe Corridor", "row": 0, "col": 4.5, "kind": "corridor"},
            {"label": "Midtown Skyline", "row": 1.5, "col": 4.0, "kind": "district"},
            {"label": "Wind Canyon", "row": 3, "col": 4.5, "kind": "wind"},
            {"label": "HV Power Lines", "row": 4, "col": 5.0, "kind": "hazard"},
            {"label": "Harbor Depot", "row": 5, "col": 1.0, "kind": "start"},
            {"label": "Med Helipad", "row": 2, "col": 8.0, "kind": "goal"},
        ],
    ),
    "harbor_storm": _build_map(
        map_id="harbor_storm",
        name="Harbor Bridge Storm",
        subtitle="Narrow Stormy Bridge vs. Wide North Span",
        description=(
            "Two crossings span Harbor Bay toward Eastside Clinic (1,8). "
            "The direct South Span is flanked on both sides by maritime storm hazards "
            "under heavy gusts, while the North Bridge provides a calmer, buffered crossing."
        ),
        layout=[
            "..........",  # Row 0: North Bridge Buffer
            "....WW..G.",  # Row 1: North Bridge Crossing + Eastside Clinic
            "..BBXXBB..",  # Row 2: Bay Pier & Storm Buoy
            "...WWWW...",  # Row 3: Narrow South Span (Windy)
            "..BXXXXB..",  # Row 4: Storm Squall Line
            ".S.BBBB...",  # Row 5: West Logistics Pier
            "..........",  # Row 6: South Seawall (blocked east by bay? Let's keep open detour)
        ],
        walkthrough_state=(3, 3),
        landmarks=[
            {"label": "North Span", "row": 0.5, "col": 4.5, "kind": "corridor"},
            {"label": "Storm Squall", "row": 4, "col": 4.5, "kind": "hazard"},
            {"label": "South Span", "row": 3, "col": 4.5, "kind": "wind"},
            {"label": "West Pier", "row": 5, "col": 1.0, "kind": "start"},
            {"label": "East Clinic", "row": 1, "col": 8.0, "kind": "goal"},
        ],
    ),
    "skyline_maze": _build_map(
        map_id="skyline_maze",
        name="Midtown Skyline Maze",
        subtitle="Dense Urban Canyons & Restricted Tower Airspace",
        description=(
            "A dense downtown delivery zone with multiple skyscrapers, a central restricted "
            "broadcast tower hazard flanked by crosswinds, and competing avenues that showcase "
            "Policy Iteration's rapid convergence over Value Iteration."
        ),
        layout=[
            "........G.",  # Row 0: North Uptown Helipad
            ".BB.BBB...",  # Row 1: Uptown Blocks
            ".B..WWW.B.",  # Row 2: Central Crosswind Plaza
            ".B..XXW.B.",  # Row 3: Restricted Broadcast Tower Hazards (3,4),(3,5)
            "....WWB...",  # Row 4: Lower Crosswind Alley
            ".S.B....B.",  # Row 5: South Station Depot
            "...B......",  # Row 6: South Crosstown Avenue
        ],
        walkthrough_state=(2, 4),
        landmarks=[
            {"label": "Crosswind Plaza", "row": 2, "col": 5.0, "kind": "wind"},
            {"label": "Restricted Tower", "row": 3, "col": 4.5, "kind": "hazard"},
            {"label": "South Depot", "row": 5, "col": 1.0, "kind": "start"},
            {"label": "Uptown Pad", "row": 0, "col": 8.0, "kind": "goal"},
        ],
    ),
}


def get_map(map_id: str) -> GridMap:
    if map_id not in PRESET_MAPS:
        raise KeyError(f"Unknown map_id '{map_id}'. Available: {list(PRESET_MAPS.keys())}")
    return PRESET_MAPS[map_id]
