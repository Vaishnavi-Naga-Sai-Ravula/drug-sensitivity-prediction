"""Optional 3D exploration of actual saved errors; never synthetic response evidence."""
import numpy as np
import plotly.graph_objects as go

def error_landscape(frame,dark=False,max_points=1500):
    required=['actual_neglog10_ic50','predicted_neglog10_ic50','drug','cell']
    if not set(required).issubset(frame):raise ValueError('Saved prediction columns are required.')
    if len(frame)>max_points:
        positions=np.sort(np.random.default_rng(42).choice(len(frame),max_points,replace=False))
        visible=frame.iloc[positions]
    else:visible=frame
    actual=visible.actual_neglog10_ic50.to_numpy(float)
    predicted=visible.predicted_neglog10_ic50.to_numpy(float)
    if not len(actual) or not (np.isfinite(actual).all() and np.isfinite(predicted).all()):
        raise ValueError('Finite nonempty saved predictions are required.')
    error=np.abs(predicted-actual)
    fig=go.Figure(go.Scatter3d(x=actual,y=predicted,z=error,mode='markers',
        marker={'size':3,'opacity':.7,'color':error,'colorscale':'Viridis','colorbar':{'title':'Absolute<br>log error'}},
        customdata=visible[['drug','cell']].to_numpy(),
        hovertemplate='Drug: %{customdata[0]}<br>Cell: %{customdata[1]}<br>Measured: %{x:.4f}<br>Predicted: %{y:.4f}<br>Absolute error: %{z:.4f}<extra></extra>'))
    low=float(min(actual.min(),predicted.min()));high=float(max(actual.max(),predicted.max()))
    fig.add_trace(go.Scatter3d(x=[low,high],y=[low,high],z=[0,0],mode='lines',
        line={'color':'#e8ba79' if dark else '#9b5410','width':5},name='Exact agreement'))
    background='#0c2230' if dark else '#f8fbfd'
    axis={'backgroundcolor':background,'gridcolor':'#36566b' if dark else '#d6e1e9','showbackground':True}
    fig.update_layout(template='plotly_dark' if dark else 'plotly_white',height=510,
        title=f'GDSC saved-test error landscape · {len(visible):,} of {len(frame):,} rows',
        scene={'xaxis':dict(axis,title='Measured −log10(IC50)'),
               'yaxis':dict(axis,title='Predicted −log10(IC50)'),
               'zaxis':dict(axis,title='Absolute log error'),
               'camera':{'eye':{'x':1.5,'y':1.6,'z':.8}}},
        paper_bgcolor='#0c1d2c' if dark else '#ffffff',font_color='#edf6fb' if dark else '#0f2a3b',
        margin=dict(l=0,r=0,t=65,b=0),uirevision='saved-error-landscape')
    from .oncology_3d import add_3d_orbit_controls
    return add_3d_orbit_controls(fig,dark=dark,radius=1.95,elevation=0.78)
