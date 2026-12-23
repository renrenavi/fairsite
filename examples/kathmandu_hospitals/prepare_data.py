"""Build the example's two small tables from open data.

population  Meta and CIESIN High Resolution Settlement Layer, on AWS (CC BY 4.0)
hospitals   Overture Maps places (CDLA Permissive 2.0)
zones       Overture Maps divisions, from OpenStreetMap (ODbL)
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as fs
import rasterio
import shapely
from pyproj import Transformer
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree

HERE = Path(__file__).parent
RELEASE = "2026-12-16.0"
POPULATION = (
    "https://dataforgood-fb-data.s3.amazonaws.com/"
    "hrsl-cogs/hrsl_general/hrsl_general-latest.vrt"
)
WEST, SOUTH, EAST, NORTH = 85.18, 27.40, 85.57, 27.83
DISTRICTS = ("काठमाडौं", "ललितपुर", "भक्तपुर")
CELL = 500  # metres
SAME_PLACE = 150  # metres; the source often lists one hospital several times
TO_UTM = Transformer.from_crs(4326, 32645, always_xy=True)


def overture(theme, kind, columns):
    source = ds.dataset(
        f"overturemaps-us-west-2/release/{RELEASE}/theme={theme}/type={kind}/",
        filesystem=fs.S3FileSystem(region="us-west-2", anonymous=True),
        format="parquet",
    )
    inside = (
        (pc.field("bbox", "xmin") < EAST)
        & (pc.field("bbox", "xmax") > WEST)
        & (pc.field("bbox", "ymin") < NORTH)
        & (pc.field("bbox", "ymax") > SOUTH)
    )
    table = source.to_table(columns=columns, filter=inside).to_pandas()
    table["name"] = table["names"].str["primary"].fillna("")
    table["shape"] = shapely.from_wkb(table["geometry"])
    return table


def municipalities():
    areas = overture(
        "divisions", "division_area", ["names", "subtype", "class", "geometry"]
    )
    land = areas[areas["class"] == "land"]
    counties = land[land["subtype"] == "county"]
    keep = counties["name"].str.startswith(DISTRICTS)
    if keep.sum() != 3:
        raise ValueError(f"expected 3 districts, found {counties['name'].tolist()}")
    valley = shapely.union_all(counties.loc[keep, "shape"].to_numpy())
    local = land[land["subtype"] == "locality"]
    centres = shapely.point_on_surface(local["shape"].to_numpy())
    return local[shapely.contains(valley, centres)].reset_index(drop=True)


def english_name(row):
    common = dict(row["names"]["common"] or [])
    return common.get("en", row["name"])


def population_cells(zones):
    with (
        rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"),
        rasterio.open(POPULATION) as source,
    ):
        window = from_bounds(WEST, SOUTH, EAST, NORTH, source.transform)
        people = source.read(1, window=window)
        transform = source.window_transform(window)
    rows, columns = np.nonzero(people > 0)
    lon, lat = rasterio.transform.xy(transform, rows, columns)
    x, y = TO_UTM.transform(np.asarray(lon), np.asarray(lat))
    cells = pd.DataFrame(
        {
            "x": (x // CELL * CELL + CELL / 2).astype(int),
            "y": (y // CELL * CELL + CELL / 2).astype(int),
            "population": people[rows, columns],
        }
    )
    points = shapely.points(lon, lat)
    cells["zone"] = ""
    for _, zone in zones.iterrows():
        shapely.prepare(zone["shape"])
        cells.loc[shapely.contains(zone["shape"], points), "zone"] = english_name(zone)
    cells = cells[cells["zone"] != ""]
    # A cell on a border is split, so each part counts towards its own zone.
    return cells.groupby(["x", "y", "zone"], as_index=False)["population"].sum()


def hospitals():
    places = overture(
        "places",
        "place",
        ["names", "basic_category", "confidence", "operating_status", "geometry"],
    )
    is_hospital = (
        (places["basic_category"] == "hospital")
        & places["name"].str.contains("hospital|अस्पताल", flags=re.IGNORECASE)
        & (places["confidence"] >= 0.8)
        & (places["operating_status"] != "permanently_closed")
    )
    found = places[is_hospital].sort_values(["confidence", "name"], ascending=False)
    points = found["shape"].to_numpy()
    x, y = TO_UTM.transform(shapely.get_x(points), shapely.get_y(points))
    xy = np.column_stack([x, y])
    near = cKDTree(xy).query_ball_point(xy, SAME_PLACE)
    keep = []
    for i, others in enumerate(near):
        if not set(others) & set(keep):
            keep.append(i)
    table = pd.DataFrame({"x": x.round(), "y": y.round(), "name": found["name"]})
    return table.iloc[keep].astype({"x": int, "y": int})


def main():
    zones = municipalities()
    cells = population_cells(zones)
    cells.round(1).to_csv(HERE / "population.csv", index=False)
    table = hospitals()
    table.to_csv(HERE / "hospitals.csv", index=False)
    print(f"{len(cells):,} cells, {cells['population'].sum():,.0f} people")
    print(f"{cells['zone'].nunique()} municipalities, {len(table)} hospitals")
    print(cells.groupby("zone")["population"].sum().round().to_string())


if __name__ == "__main__":
    main()
