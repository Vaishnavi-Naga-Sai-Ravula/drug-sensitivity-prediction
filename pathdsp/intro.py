"""Viewport-native intro and browser-persisted presentation preferences."""
import hashlib
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as legacy

ROOT=Path(__file__).resolve().parents[1]
INTRO_DIR=ROOT/'ui/intro'
# Register the existing video endpoint without displaying a legacy iframe.
_assets=legacy.declare_component('pathdsp_intro',path=str(INTRO_DIR))
_PORTAL_JS=(INTRO_DIR/'portal.js').read_text(encoding='utf-8')
_PORTAL_CSS=(INTRO_DIR/'portal.css').read_text(encoding='utf-8')
_VIDEO_REVISION=hashlib.sha256((INTRO_DIR/'intro.mp4').read_bytes()).hexdigest()[:12]


def cinematic_intro():
    portal=st.components.v2.component('cinematic_portal',js=_PORTAL_JS,css=_PORTAL_CSS,isolate_styles=False)
    generation=st.session_state.get('intro_generation',0)
    st.session_state.setdefault('dark_mode',True)
    st.session_state.setdefault('reduce_motion',False)
    active=not st.session_state.get('intro_finished',False)
    result=portal(data={'active':active,'generation':generation,
        'theme':st.session_state.get('_theme_preference','default') if st.session_state.get('_preferences_loaded') else None,
        'reduced':st.session_state['reduce_motion'],
        'video_url':f'component/pathdsp.intro.pathdsp_intro/intro.mp4?rev={_VIDEO_REVISION}'},key='cinematic_portal',height=0,
        default={'preferences':None,'finished':None},on_preferences_change=lambda:None,on_finished_change=lambda:None)
    preferences=result.get('preferences')
    if isinstance(preferences,dict) and not st.session_state.get('_preferences_loaded'):
        choice=preferences.get('theme')
        st.session_state['_theme_preference']=choice if choice in ('dark','light') else 'default'
        st.session_state['theme_choice']=st.session_state['_theme_preference']
        st.session_state['dark_mode']=preferences.get('theme')!='light'
        st.session_state['reduce_motion']=bool(preferences.get('reduced',False))
        st.session_state['_preferences_loaded']=True
    event=result.get('finished')
    if isinstance(event,dict) and event.get('generation')==generation and active:
        st.session_state['intro_finished']=True
        st.session_state['_intro_exit_reason']=event.get('reason')
        st.rerun()
    if active:
        st.markdown('<style>.stApp{background:#050d17!important}.st-key-skip_intro_fallback{position:fixed;right:24px;top:24px;z-index:99999}body.pathdsp-intro-live .st-key-skip_intro_fallback{display:none}</style>',unsafe_allow_html=True)
        if st.button('Skip Intro · open workspace',key='skip_intro_fallback'):
            st.session_state['intro_finished']=True
            st.rerun()
        st.stop()
    else:
        st.markdown('<style>.st-key-cinematic_portal{position:absolute!important;height:0!important;min-height:0!important;margin:0!important;padding:0!important;overflow:hidden!important;pointer-events:none!important}</style>',unsafe_allow_html=True)


def replay_intro():
    st.session_state['intro_finished']=False
    st.session_state['intro_generation']=st.session_state.get('intro_generation',0)+1
