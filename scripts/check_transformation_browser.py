"""Real Chromium smoke checks for cinematic navigation and five research pages."""
from pathlib import Path
import argparse
import json
import re
from playwright.sync_api import sync_playwright

parser=argparse.ArgumentParser()
parser.add_argument('--url',default='http://127.0.0.1:8514')
URL=parser.parse_args().url
OUT=Path('.local_training/cinematic_v2/acceptance');OUT.mkdir(parents=True,exist_ok=True)
results={}
with sync_playwright() as p:
    browser=p.chromium.launch(channel='chrome',headless=True)
    page=browser.new_page(viewport={'width':1440,'height':1000})
    errors=[]
    page.on('pageerror',lambda err:errors.append(str(err)))
    page.goto(URL)
    def choose_theme(name):
        page.get_by_role('combobox',name='Theme',exact=True).click()
        page.get_by_role('option',name=name,exact=True).wait_for(timeout=15000)
        page.get_by_role('option',name=name,exact=True).click()

    overlay=page.locator('#pathdsp-intro-overlay')
    overlay.wait_for(timeout=60000)
    assert overlay.bounding_box()=={'x':0,'y':0,'width':1440,'height':1000}
    assert page.locator('iframe').count()==0
    page.screenshot(path=str(OUT/'intro_desktop.png'))
    video=page.locator('#pathdsp-intro-video')
    page.wait_for_function('document.querySelector("#pathdsp-intro-video")?.currentTime > .2')
    results['video_duration']=video.evaluate('(v)=>v.duration')
    page.get_by_role('radio',name='Overview',exact=True).wait_for(timeout=45000)
    overlay.wait_for(state='detached')
    assert page.get_by_role('combobox',name='Theme').input_value()=='Default (Dark)'
    results['fullscreen_and_natural_end']=True
    page.get_by_role('button',name='Replay Intro',exact=True).click()
    page.locator('#pathdsp-skip-intro').click()
    page.get_by_role('radio',name='Overview',exact=True).wait_for()
    overlay.wait_for(state='detached')
    results['component_skip_and_replay']=True
    studio=page.frame_locator('iframe').first
    studio.get_by_role('button',name='01 DNA helix').wait_for()
    dna=studio.locator('canvas').evaluate('()=>window.pathdspScene')
    assert dna['scene']=='dna' and abs(dna['tiltRadians'])>.4 and dna['pointCount']==86
    for button,scene,count in [('02 Molecule','molecule',59),('03 Cell landscape','cell',9),
                               ('04 Feature atlas','atlas',60),('05 Drug–gene network','pathway',30)]:
        studio.get_by_role('button',name=button,exact=True).click()
        state=studio.locator('canvas').evaluate('()=>window.pathdspScene')
        assert (state['scene'],state['pointCount'])==(scene,count),state
    results['scientific_scenes']='passed'
    choose_theme('Light')
    page.wait_for_function("localStorage.getItem('pathdsp.theme.v2')==='light'")
    page.reload()
    page.locator('#pathdsp-skip-intro').click()
    page.get_by_role('radio',name='Overview',exact=True).wait_for()
    assert page.get_by_role('combobox',name='Theme').input_value()=='Light'
    results['light_preference_persists']=True
    for theme in ('light','dark'):
        if theme=='dark':
            page.evaluate('window.scrollTo(0,0)')
            choose_theme('Dark')
        for name in ('Overview','Predict','Evaluation','Explainability','Methods & deploy'):
            page.locator('[data-testid="stRadioOption"]').filter(has_text=re.compile('^'+re.escape(name)+'$')).click()
            page.wait_for_timeout(1400)
            page.get_by_role('heading',level=1).first.wait_for(timeout=120000) if name!='Overview' else None
            assert page.locator('[data-testid="stException"]').count()==0, page.locator('body').inner_text()[-2000:]
            assert page.get_by_role('button',name='Replay Intro',exact=True).count()==1
            page.screenshot(path=str(OUT/f'{theme}_{name.replace(" & ","_")}.png'),full_page=False)
            results[theme+'_'+name]='passed'
    page.locator('[data-testid="stRadioOption"]').filter(has_text=re.compile('^Predict$')).click()
    drug=page.get_by_role('combobox',name='Drug',exact=True)
    drug.fill('Afatinib');page.get_by_role('option',name='Afatinib',exact=True).click()
    cell=page.get_by_role('combobox',name='Cancer cell line',exact=True)
    cell.fill('ACH-000681');page.get_by_role('option',name='ACH-000681',exact=True).click()
    page.get_by_role('button',name='Predict response',exact=True).click()
    page.get_by_text('13.77',exact=True).wait_for(timeout=60000)
    page.get_by_text('0.704',exact=True).wait_for(timeout=60000)
    assert page.locator('[data-testid="stException"]').count()==0
    gauge=page.frame_locator('iframe[title="IC50 response gauge with exact model output and descriptive scale"]')
    gauge.locator('#segments path').first.wait_for(timeout=30000)
    assert gauge.locator('#segments path').count()==4
    expected=-90+180*float(gauge.locator('section').get_attribute('data-position'))
    gauge.locator('#needle').evaluate("(e, angle)=>new Promise((resolve,reject)=>{const started=Date.now();function check(){if(Math.abs(Number(e.getAttribute('transform')?.split(' ')[0]?.slice(7))-angle)<1e-6)resolve();else if(Date.now()-started>3500)reject(Error('Needle did not settle'));else requestAnimationFrame(check)}check()})",expected)
    gauge.locator('section').screenshot(path=str(OUT/'gauge_dark.png'))
    results['afatinib_prediction_with_gauge']='passed' 
    page.get_by_text('Explore a public molecular conformer',exact=True).click()
    page.get_by_role('button',name='Load molecular structure',exact=True).click()
    page.get_by_role('link',name='PubChem CID 10184653',exact=True).wait_for(timeout=30000)
    results['public_molecular_structure']='passed'
    page.screenshot(path=str(OUT/'afatinib_prediction.png'),full_page=True)
    def predict_pair(drug_name,cell_name):
        for label,value in [('Drug',drug_name),('Cancer cell line',cell_name)]:
            page.get_by_role('combobox',name=label,exact=True).fill(value)
            page.get_by_role('option',name=value,exact=True).click()
        page.get_by_role('button',name='Predict response',exact=True).click()
        page.get_by_role('heading',name=f'{drug_name} × {cell_name}',exact=True).wait_for(timeout=60000)

    predict_pair('17-AAG','ACH-000001')
    page.get_by_text('0.2459',exact=True).wait_for()
    assert page.get_by_text('No compatible reference for this drug.',exact=True).count()==0
    assert page.get_by_text('Interactive concentration axis',exact=True).count()==0
    gauge.locator('#scale-type').get_by_text('RELATIVE Z-SCORE',exact=True).wait_for()
    assert gauge.locator('#segments path').count()==4
    assert gauge.locator('body').evaluate('e=>e.scrollHeight<=innerHeight+2')
    choose_theme('Light')
    page.get_by_text('0.2459',exact=True).wait_for()
    choose_theme('Default (Dark)')
    page.get_by_text('0.2459',exact=True).wait_for()
    predict_pair('5-Fluorouracil','ACH-000007')
    page.get_by_text('18.38',exact=True).wait_for()
    page.get_by_text('-0.881',exact=True).wait_for()
    page.get_by_text('No measured response for this pair.',exact=True).wait_for()
    gauge.locator('#scale-type').get_by_text('RELATIVE Z-SCORE',exact=True).wait_for()
    assert gauge.locator('#segments path').count()==4
    assert float(gauge.locator('section').get_attribute('data-position'))>.5
    assert gauge.locator('body').evaluate('e=>e.scrollHeight<=innerHeight+2')
    results['both_screenshot_pairs_and_theme_preservation']='passed'

    predict_pair('Erlotinib','ACH-000109')
    page.get_by_text('-3.773',exact=True).wait_for()
    page.get_by_text('-4.145',exact=True).wait_for()
    assert gauge.locator('#segments path').count()==4
    assert page.get_by_text('Interactive concentration axis',exact=True).count()==0
    results['erlotinib_extreme_scores']='passed'

    page.set_viewport_size({'width':390,'height':844})
    page.evaluate('window.scrollTo(0,0)')
    page.get_by_text('Reduce motion',exact=True).click()
    page.wait_for_timeout(600)
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+2')
    page.screenshot(path=str(OUT/'mobile_reduced_motion.png'))
    assert gauge.locator('body').evaluate('e=>e.scrollHeight<=innerHeight+2')
    results['mobile_layout']='passed'
    for name in ('Overview','Evaluation','Explainability','Methods & deploy'):
        page.locator('[data-testid="stRadioOption"]').filter(has_text=re.compile('^'+re.escape(name)+'$')).click()
        page.wait_for_timeout(1200)
        assert page.locator('[data-testid="stException"]').count()==0
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+2')
    results['mobile_all_sections']='passed'
    results['page_errors']=errors
    assert not errors,errors
    blocked=browser.new_context()
    blocked.add_init_script("HTMLMediaElement.prototype.play=function(){return Promise.reject(new DOMException('Blocked for test','NotAllowedError'))}")
    fallback=blocked.new_page();fallback.goto(URL)
    fallback.locator('#pathdsp-play-intro').wait_for(timeout=60000)
    fallback.locator('#pathdsp-skip-intro').click()
    fallback.get_by_role('radio',name='Overview',exact=True).wait_for()
    results['autoplay_blocked_skip_fallback']='passed';blocked.close()
    reduced=browser.new_context(reduced_motion='reduce')
    reduced_page=reduced.new_page();reduced_page.goto(URL)
    reduced_page.get_by_role('radio',name='Overview',exact=True).wait_for(timeout=60000)
    results['system_reduced_motion_skips_intro']='passed';reduced.close()
    failed=browser.new_context();failed.route('**/intro.mp4*',lambda route:route.abort())
    failed_page=failed.new_page();failed_page.goto(URL)
    failed_page.get_by_role('radio',name='Overview',exact=True).wait_for(timeout=60000)
    results['video_failure_opens_workspace']='passed';failed.close()
    mobile=browser.new_page(viewport={'width':390,'height':844},is_mobile=True,has_touch=True)
    mobile.goto(URL)
    mobile_overlay=mobile.locator('#pathdsp-intro-overlay')
    mobile_overlay.wait_for()
    assert mobile_overlay.bounding_box()=={'x':0,'y':0,'width':390,'height':844}
    assert mobile.locator('#pathdsp-intro-video').evaluate("(e)=>getComputedStyle(e).objectFit")=='contain'
    mobile.screenshot(path=str(OUT/'intro_mobile.png'))
    mobile.locator('#pathdsp-skip-intro').click()
    mobile.get_by_role('radio',name='Overview',exact=True).wait_for()
    results['mobile_intro_and_safe_framing']='passed'
    browser.close()
(OUT/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print(json.dumps(results,indent=2))
