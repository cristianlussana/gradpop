"""Post-processing shared by all datasets: 6-hourly -> daily products.

The day definitions, aggregation rules and file conventions are those of the
NORA3 daily datasets (repo NORA3_postproc, nora3_6h/daily.py and
scripts/make_daily.py), so that products of different datasets can be used
side by side:

  rules.py   day definitions (0606, 1818, 0000), the five stamps of a day,
             aggregation rules (sum, mean4, max4, min4, trap, uvdir), BitRound
  derive.py  derived fields (specific / relative humidity, wind speed and direction)
  daily.py   generic engine: a dataset Product (variables, reader, grid) ->
             monthly daily files per definition and kind
"""
