import os
os.environ['USERPROFILE']='C:/Users/vaish'
os.environ['HOME']='C:/Users/vaish'
from tests.test_interface import workspace_app
a=workspace_app(); a.radio[0].set_value('Predict').run()
a.selectbox(key='predict_catalogue_drug').set_value('Leflunomide')
a.selectbox(key='predict_catalogue_cell').set_value('SIDM00218')
next(b for b in a.button if b.label=='Predict response').click().run()
assert not a.exception,list(a.exception)
before=[(m.label,m.value) for m in a.metric]
assert any('Q25/Q75 reference' in e.label for e in a.expander)
next(b for b in a.button if b.label=='Run 30-pass variability check').click().run()
assert not a.exception,list(a.exception)
assert before==[(m.label,m.value) for m in a.metric]
assert len(a.session_state['mc_diagnostic'][2])==30
next(b for b in a.button if b.label=='Rank cell lines for selected drug').click().run()
assert not a.exception,list(a.exception)
_,source,frame=a.session_state['cell_line_ranking']
assert source=='GDSC' and len(frame)==319
assert before==[(m.label,m.value) for m in a.metric]
a.radio[0].set_value('Methods & deploy').run()
assert not a.exception,list(a.exception)
assert any('FNN–XGBoost research' in e.label for e in a.expander)
print('PASS: quartile, MC, 319-cell ranking, unchanged metrics, Methods research view')
