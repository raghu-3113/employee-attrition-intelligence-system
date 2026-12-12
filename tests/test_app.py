"""Run the real Streamlit widgets without a web server."""

from streamlit.testing.v1 import AppTest

from attrition.data import ROOT


def test_overview_filters_and_reset():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=25).run()
    assert not app.exception and not app.error
    assert len(app.get("plotly_chart")) == 2
    app.selectbox(key="department").select("Sales").run()
    assert any("Showing 446" in tag.proto.body for tag in app.main.get("html"))
    app.selectbox(key="tenure").select("<1").run()
    assert app.warning
    app.selectbox(key="department").select("Human Resources").run()
    assert app.info and not app.get("download_button") and not app.exception
    app.sidebar.button[0].click().run()
    assert app.selectbox(key="department").value == "All departments"
    assert not app.warning and not app.error and not app.exception


def test_explorer_model_and_report():
    app = AppTest.from_string(
        """
from attrition.explorer import explorer
from attrition.data import load_data
data = load_data()
explorer(data.loc[data.Department == "Sales"],data)
""",
        default_timeout=25,
    ).run()
    assert not app.exception and not app.error
    app.selectbox[0].select("XGBoost").run()
    app.selectbox[-1].select("High").run()
    assert not app.exception
    report = app.dataframe[-1].value
    assert report.Band.eq("High").all() and len(report) > 0
    assert report.Department.eq("Sales").all()
    assert app.get("download_button")[0].label == f"Export {len(report):,} rows"


def test_threshold_explorer():
    app = AppTest.from_string(
        """
from attrition.explorer import review
from attrition.data import load_data
review(load_data())
""",
        default_timeout=25,
    ).run()
    assert not app.exception
    assert app.dataframe[1].value.Flagged.tolist() == [15, 5]
    assert app.dataframe[-1].value.Rows.sum() == 294
    app.slider[0].set_value(0).run()
    assert app.dataframe[1].value.Flagged.tolist() == [47, 247]
