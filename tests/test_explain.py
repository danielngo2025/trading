from web.api.explain import thesis_factors

REPORT = r"""**2. Action Plan**

| Item | Detail | Note |
|---|---|---|
| Entry | $74 | x |

**3. Thesis**

| Factor | Evidence | Effect on Forecast |
|:---|---|---:|
| **Court order** | Cleared \| Dec 23 | Primary driver |
| Leverage | D/E 1.5x | Bearish |

**4. Upcoming Catalysts**

| Timing | Event | Effect |
|---|---|---|
| Q1 | Vote | Up |
"""


def test_reads_only_the_thesis_table():
    assert thesis_factors(REPORT) == [{"factor": "Court order", "effect": "Primary driver"},
                                      {"factor": "Leverage", "effect": "Bearish"}]


def test_reports_without_the_table_give_no_factors():
    assert thesis_factors("## Rating: Sell\n\nNo table here.") == []
    assert thesis_factors("") == []
