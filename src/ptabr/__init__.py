"""Read, summarize and check 2D and structure property tables in model geometry files."""
import os

# pyogrio brings its own GDAL. If the environment points it at another GDAL's plugins
# (OSGeo4W does), each one fails to load with a DLL error. No plugin is needed here.
# Must run before geopandas / pyogrio is imported.
os.environ.pop("GDAL_DRIVER_PATH", None)
