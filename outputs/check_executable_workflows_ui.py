from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
with patch('pathlib.Path.home',return_value=Path('C:/Users/vaish')):
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=120)
    app.session_state['intro_finished']=True
    app.run()
    app.radio[0].set_value('Methods & deploy').run()
    assert not app.exception, app.exception
    assert any('Raw expression' in tab.label for tab in app.tabs)
    next(b for b in app.button if b.label=='Run research ensemble').click().run()
    assert not app.exception, app.exception
    table=app.session_state['live_ensemble_result']
    assert len(table)==3
    assert table['drug'].nunique()==1
    app.selectbox(key='theme_choice').set_value('light').run()
    assert not app.exception, app.exception
    app.selectbox(key='theme_choice').set_value('dark').run()
    assert not app.exception, app.exception
    print('PASS: Methods research tabs, live 3-model inference, persistence, light/dark reruns.')
