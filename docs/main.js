'use strict';
const $ = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const reduce = matchMedia('(prefers-reduced-motion: reduce)');
let zh = false;
const t = (en, cn) => zh ? cn : en;
const pair = (row, i) => row[i + Number(zh)];
const img = name => 'assets/' + name + '.png';
const showIcon = (button, name) => $(button).querySelector('use').setAttribute('href','#i-'+name);
const label = (id, en, cn) => {
  const button = $(id);
  button.title = t(en,cn);
  button.setAttribute('aria-label',button.title);
};
const pad = num => String(num).padStart(2,'0');
const frameDuration = isEdited => isEdited ? 5500 : 2900;
const openDialog = () => $('info').open || $('viewer').open;
const hasPaper = $('paper').dataset.pdf;
const benchmarks = [
  ['c3-edit', c3Cases],
  ['veriedit-bench', veriCases],
  ['paintbench', paintCases]
].map(([id, rows]) => {
  const section=$(id);
  section.append($('benchmarkPair').content.cloneNode(true));
  const panel=section.querySelector('.bench-pair');
  panel.id=id+'-pair';
  const group={
    rows, panel, index:0, choices:section.querySelector('.bench-choices'),
    photo:panel.querySelector('.bench-photo'), play:panel.querySelector('.bench-play'),
    expand:panel.querySelector('.bench-expand'), input:panel.querySelector('.bench-input'),
    result:panel.querySelector('.bench-result'), sourceImage:panel.querySelector('.bench-input-image'),
    resultImage:panel.querySelector('.bench-edited-image'), edited:true,
    running:!reduce.matches, inView:false, timer:null
  };
  group.input.onclick=()=>setExamplePhase(group,false,false);
  group.result.onclick=()=>setExamplePhase(group,true,false);
  group.play.onclick=()=>setExamplePhase(group,group.running?group.edited:!group.edited,!group.running);
  group.expand.onclick=group.photo.onclick=()=>openCollection(rows,group.index,group.edited);
  group.sourceImage.onload=group.resultImage.onload=()=>scheduleExample(group);
  return group;
});
const textElements = all('[data-zh]');
textElements.forEach(el => el.dataset.en = el.textContent);

let current = 0, edited = true, running = !reduce.matches, sceneToken = 0;
let timer, storyTimer, stageVisible = true, traceVisible = false;
let trial = 0, storyPlay = false, startedStory = false;
let drawn = 0, collectionIndex = null, collectionEdited = true;
function pairPath(row,isEdit) { return img(row[0]+(isEdit?'-ours':'-input')); }
function sceneCaption(element, instruction) {
  const tag=document.querySelector('.scene-instructions .enhancement').cloneNode(true);
  element.replaceChildren(tag,' ',instruction);
}

let collection=archive;
const contentRatio = row => row[5]/row[6];
function scheduleExample(group){
  clearTimeout(group.timer);
  if(!group.inView || !group.running || document.hidden || openDialog())return;
  if(![group.sourceImage,group.resultImage].every(im=>im.complete && im.naturalWidth))return;
  group.timer=setTimeout(()=>setExamplePhase(group,!group.edited,true),frameDuration(group.edited));
}
function refreshPlayback(){
  schedule();
  storySchedule();
  benchmarks.forEach(scheduleExample);
}
function setExamplePhase(group,isEdited,playing){
  group.edited=isEdited;
  group.running=playing;
  group.input.setAttribute('aria-pressed',String(!isEdited));
  group.result.setAttribute('aria-pressed',String(isEdited));
  group.sourceImage.setAttribute('aria-hidden',String(isEdited));
  group.resultImage.setAttribute('aria-hidden',String(!isEdited));
  group.photo.classList.toggle('show-input',!isEdited);
  group.play.querySelector('use').setAttribute('href',playing?'#i-pause':'#i-play');
  group.play.title=playing?t('Pause animation','暂停播放'):t('Play animation','自动播放');
  group.play.setAttribute('aria-label',group.play.title);
  group.photo.setAttribute('aria-label',isEdited?group.resultImage.alt:group.sourceImage.alt);
  scheduleExample(group);
}
function selectExample(group,i){
  const {rows,panel,choices}=group;
  const row=rows[i];
  const changed=group.row!==row;
  group.row=row;
  group.index=i;
  panel.style.setProperty('--ratio',contentRatio(row));
  panel.querySelector('p').textContent=pair(row,3);
  [...choices.children].forEach((b,n)=>b.setAttribute('aria-pressed',String(i===n)));
  group.sourceImage.alt=pair(row,1)+' · '+t('Input','原图');
  group.resultImage.alt=pair(row,1)+' · '+t('Edited','编辑结果');
  group.expand.title=t('View full frame','查看完整画面');
  group.expand.setAttribute('aria-label',group.expand.title);
  if(changed){
    group.sourceImage.style.transition='none';
    group.resultImage.src=pairPath(row,true);
    group.sourceImage.src=pairPath(row,false);
    requestAnimationFrame(()=>requestAnimationFrame(()=>group.sourceImage.style.removeProperty('transition')));
  }
  setExamplePhase(group,changed?true:group.edited,group.running);
}
function renderExamples(group){
  group.choices.replaceChildren(...group.rows.map((row,i)=>{
    const b=document.createElement('button');
    b.textContent=pair(row,1);
    b.setAttribute('aria-controls',group.panel.id);
    b.onclick=()=>selectExample(group,i);
    return b;
  }));
  selectExample(group,group.index);
}
function openCollection(rows,i,phase=true){
  collection=rows;
  showCollection(i,phase);
  $('viewer').showModal();
  refreshPlayback();
}
function showCollection(i,phase=true){
  collectionIndex=(i+collection.length)%collection.length;
  collectionEdited=phase;
  const scene=collection[collectionIndex];
  const group=benchmarks.find(g=>g.rows===collection);
  $('viewer').classList.toggle('bench-view',Boolean(group));
  if(group){
    if(collectionIndex!==group.index)selectExample(group,collectionIndex);
    $('viewer').style.setProperty('--ratio',contentRatio(scene));
  }
  $('viewerTitle').textContent=scene[1+Number(zh)];
  if(group) $('viewerText').textContent=pair(scene,3);
  else sceneCaption($('viewerText'),pair(scene,3));
  $('viewerText').scrollTop=0;
  $('viewImage').src=pairPath(scene,phase);
  $('viewImage').alt=$('viewerTitle').textContent+' · '+(phase?t('Edited','编辑后'):t('Input','原图'));
  $('vEdit').setAttribute('aria-pressed',String(phase));
  $('vInput').setAttribute('aria-pressed',String(!phase));
  resetZoom();
}
function archiveTiles(){
  const cards=archive.map((scene,i)=>{
    const card=document.createElement('article');
    const b=document.createElement('button');
    const im=new Image();
    im.alt='';im.loading='lazy';im.src=pairPath(scene,true);
    const title=document.createElement('span');
    title.textContent=scene[1+Number(zh)];
    b.setAttribute('aria-haspopup','dialog');
    b.append(im,title);
    b.onclick=()=>openCollection(archive,i);
    const caption=document.createElement('p');
    sceneCaption(caption,pair(scene,3));
    card.append(b,caption);
    return card;
  });
  $('earlyGrid').replaceChildren(...cards);
}
$('viewer').addEventListener('close',()=>{
  collectionIndex=null;
  $('viewer').classList.remove('bench-view');
  updateCaption();
  stateUI();
});
function stateUI() {
  if(collectionIndex!==null){showCollection(collectionIndex,collectionEdited);return}
  const s=scenes[current];
  for (const id of ['resultBtn','vEdit']) $(id).setAttribute('aria-pressed',String(edited));
  for (const id of ['sourceBtn','vInput']) $(id).setAttribute('aria-pressed',String(!edited));
  $('sourcePic').classList.toggle('shown',!edited);
  $('sourcePic').setAttribute('aria-hidden',String(edited));
  $('resultPic').setAttribute('aria-hidden',String(!edited));
  if ($('viewer').open) {
    $('viewImage').src = pairPath(s,edited);
    $('viewImage').alt = pair(s,2) + ' · ' + (edited ? t('Edited','编辑后') : t('Input','原图'));
  }
  showIcon('play',running?'pause':'play');
  label('play',running?'Pause animation':'Play animation',running?'暂停过渡':'播放过渡');
}
function schedule() {
  clearTimeout(timer);
  if (!running || document.hidden || openDialog() || !stageVisible || drawn!==current) return;
  timer=setTimeout(()=>{
    if ($('sourcePic').complete && $('sourcePic').naturalWidth) {
      edited=!edited;
      stateUI();
    }
    schedule();
  },frameDuration(edited));
}
function choosePhase(showEdit) {
  if(collectionIndex!==null){showCollection(collectionIndex,showEdit);return}
  running=false;
  edited=showEdit;
  stateUI();
  schedule();
}
function togglePlayback() {
  running=!running;
  if(running) edited=!edited;
  stateUI();
  schedule();
}
function updateCaption() {
  const s=scenes[current];
  $('index').textContent=pad(current+1);
  $('sceneName').textContent=$('viewerTitle').textContent=pair(s,2);
  $('request').textContent=pair(s,4);
  sceneCaption($('viewerText'),pair(s,4));
  $('viewerText').scrollTop=0;
  $('resultPic').alt=pair(s,2)+' · '+t('Edited','编辑后');
  $('sourcePic').alt=pair(s,2)+' · '+t('Input','原图');
  $('details').textContent=({
    helicopter:t('Illustrative trial from a paused experiment.','已暂停实验中的开发示例。'),
    kowloon:t('Development example with a revised lighting request.','开发示例，灯光要求在实验中有调整。')
  })[s[0]] || t('Selected development examples with abridged requests.','开发阶段的场景示例，编辑指令已简写。');
  [...$('strip').children].forEach((b,i)=>{
    b.setAttribute('aria-current',String(i===current));
    b.title=pair(scenes[i],2);
    b.setAttribute('aria-label',pad(i+1)+' · '+b.title);
  });
}
function thumbs(){
  $('sceneTotal').textContent=pad(scenes.length);
  scenes.forEach((s,i)=>{
    const b=document.createElement('button');
    b.className='thumb';
    const image=new Image();
    image.src=pairPath(s,true);
    image.alt='';
    image.decoding='async';
    image.fetchPriority='low';
    b.append(image);
    b.addEventListener('click',()=>setScene(i));
    $('strip').append(b);
  });
}
function resetZoom() {
  $('viewImage').parentElement.classList.remove('zoomed');
}
async function setScene(i) {
  const id=++sceneToken;
  current=(i+scenes.length)%scenes.length;
  const scene=scenes[current];
  clearTimeout(timer);
  resetZoom();
  const strip=$('strip');
  const tab=strip.children[current];
  if(strip.scrollWidth>strip.clientWidth){
    const offset=tab.getBoundingClientRect().left-strip.getBoundingClientRect().left;
    strip.scrollTo({left:strip.scrollLeft+offset-(strip.clientWidth-tab.clientWidth)/2,behavior:reduce.matches?'instant':'smooth'});
  }
  const next=new Image();
  next.src=pairPath(scene,true);
  try { await next.decode() } catch {}
  if(id!==sceneToken) return;
  const previous = edited ? $('resultPic') : $('sourcePic');
  if (!reduce.matches && previous.complete && previous.naturalWidth) {
    const cover=previous.cloneNode(false);
    cover.removeAttribute('id');
    cover.alt='';
    cover.setAttribute('aria-hidden','true');
    cover.style.objectPosition=getComputedStyle(previous).objectPosition;
    cover.style.opacity='1';
    $('pictures').append(cover);
    cover.animate([{opacity:1},{opacity:0}],{duration:430,fill:'forwards'}).finished.then(()=>cover.remove());
  }
  edited=true;
  $('sourcePic').style.transition='none';
  $('sourcePic').classList.remove('shown');
  $('resultPic').src=next.src;
  $('sourcePic').src=pairPath(scene,false);
  $('stage').style.setProperty('--pos',scene[1]+'%');
  requestAnimationFrame(()=>requestAnimationFrame(()=>$('sourcePic').style.removeProperty('transition')));
  drawn=current;
  if(collectionIndex!==null)return;
  updateCaption();
  stateUI();
  schedule();
}
function change(n){
  if(collectionIndex!==null) showCollection(collectionIndex+n);
  else setScene(current+n);
}
for(const id of ['prev','vPrev']) $(id).onclick=()=>change(-1);
for(const id of ['next','vNext']) $(id).onclick=()=>change(1);
for(const id of ['sourceBtn','vInput']) $(id).onclick=()=>choosePhase(false);
for(const id of ['resultBtn','vEdit']) $(id).onclick=()=>choosePhase(true);
$('play').onclick=togglePlayback;
$('expand').onclick=()=>{
  $('viewer').showModal();
  resetZoom();
  stateUI();
  refreshPlayback();
};
function zoomPoint(ev) {
  const rect=ev.currentTarget.parentElement.getBoundingClientRect();
  ev.currentTarget.style.setProperty('--x',100*(ev.clientX-rect.left)/rect.width+'%');
  ev.currentTarget.style.setProperty('--y',100*(ev.clientY-rect.top)/rect.height+'%');
}
$('viewImage').addEventListener('pointermove',zoomPoint);
$('viewImage').onclick=e=>{
  zoomPoint(e);
  e.currentTarget.parentElement.classList.toggle('zoomed');
};
for (const target of [$('stage'),$('viewer'),$('strip')]) {
  target.addEventListener('keydown',e=>{
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
      e.preventDefault();
      change(e.key==='ArrowLeft'?-1:1);
      if (target===$('strip')) $('strip').children[current].focus({preventScroll:true});
    }
    if(e.code==='Space'&&e.target===$('stage')){ e.preventDefault();togglePlayback() }
  });
  if(target===$('strip')) continue;
  let down;
  target.addEventListener('touchstart',e=>{
    if(e.touches.length===1 && !e.target.closest('button,.zoomed')) down=e.touches[0];
    else down=null;
  },{passive:true});
  target.addEventListener('touchend',e=>{
    if(!down) return;
    const end=e.changedTouches[0], dx=end.clientX-down.clientX;
    if(Math.abs(dx)>48 && Math.abs(dx)>Math.abs(end.clientY-down.clientY)*1.7) change(dx<0?1:-1);
    down=null;
  },{passive:true});
}

function renderTrials(){
  $('steps').replaceChildren();
  trials.forEach((r,i)=>{
    const b=document.createElement('button');
    b.className='step';
    b.innerHTML='<span>'+r[0]+'</span><strong>'+pair(r,2)+'</strong><p>'+pair(r,4)+'</p>';
    b.onclick=()=>{storyPlay=false;startedStory=true;displayTrial(i)};
    $('steps').append(b);
    if(i>0&&!$('traceImages').children[i]){
      const im=new Image(); im.alt=''; im.loading='lazy'; im.src=img(r[1]); $('traceImages').append(im);
    }
  });
  displayTrial(trial);
}
function displayTrial(i) {
  trial=i;
  [...$('traceImages').children].forEach((image,n)=>{
    image.classList.toggle('shown',n===i);
    image.alt=n===i?pair(trials[i],4):'';
    $('steps').children[n].setAttribute('aria-pressed',String(n===i));
  });
  $('runLabel').textContent=t('Trial ','实验 ')+trials[i][0];
  showIcon('trackPlay',storyPlay?'pause':'play');
  label('trackPlay',storyPlay?'Pause trials':'Play trials',storyPlay?'暂停实验回放':'播放实验');
  storySchedule();
}
function storySchedule(){
  clearTimeout(storyTimer);
  if(!traceVisible||!storyPlay||document.hidden||openDialog()) return;
  storyTimer=setTimeout(()=>displayTrial((trial+1)%trials.length),4300);
}
$('trackPlay').onclick=()=>{storyPlay=!storyPlay;startedStory=true;displayTrial(storyPlay?(trial+1)%trials.length:trial)};

const outputs=[true,true];
function renderMeasures(){
  $('measures').replaceChildren();
  measurements.forEach((m,i)=>{
    const card=document.createElement('article');
    card.className='example';
    card.innerHTML='<button class="artwork '+m[0]+'"><img alt="" loading="lazy" src="'+img(m[0]+'-selected')+'"><img alt="" loading="lazy" src="'+img(m[0]+'-input')+'"><span class="glass"></span></button><h3>'+pair(m,1)+'</h3><p>'+pair(m,3)+'</p><dl class="example-values"><div><dt>'+t('Requested','目标')+'</dt><dd>'+m[5]+' px</dd></div><div><dt>'+pair(m,7)+'</dt><dd>'+m[6]+' px</dd></div></dl>';
    const b=card.querySelector('button');
    const sync=()=>{
      b.children[1].classList.toggle('shown',!outputs[i]);
      b.children[2].textContent=outputs[i]?t('Show input','查看原图'):t('Show edit','查看编辑');
      b.setAttribute('aria-label',pair(m,1)+' · '+b.children[2].textContent);
    };
    b.onclick=()=>{outputs[i]=!outputs[i];sync()};
    sync(); $('measures').append(card);
  });
}
function popup(title,html){
  $('infoText').innerHTML='<h2>'+title+'</h2>'+html;
  $('info').showModal();
  $('info').scrollTop=0;
  refreshPlayback();
}
all('dialog').forEach(d=>{
  d.querySelector('.close').onclick=()=>d.close();
  d.addEventListener('close',refreshPlayback);
  d.addEventListener('click',ev=>{if(ev.target===d && d===$('info'))d.close()});
});
function cite(){
  popup(t('Cite this work','引用本文'),'<pre id="bib"></pre><button id="copy" class="btn solid"><svg><use href="#i-copy"/></svg><span>'+t('Copy BibTeX','复制 BibTeX')+'</span></button>');
  $('bib').textContent=citation;
  $('copy').onclick=async()=>{
    let copied=false;
    try{ await navigator.clipboard.writeText(citation);copied=true }catch{
      const r=document.createRange();r.selectNodeContents($('bib'));const sel=getSelection();sel.removeAllRanges();sel.addRange(r);
      try{copied=document.execCommand('copy')}catch{}
      if(copied)sel.removeAllRanges();
    }
    $('copy').lastElementChild.textContent=copied?t('Copied','已复制'):t('Select and copy the text above','请选中并复制上方文字');
  };
}
$('cite').onclick=$('citeFoot').onclick=cite;
$('notesBtn').onclick=()=>popup(t('About the gallery','关于场景图集'),about.map(p=>'<p>'+pair(p,0)+'</p>').join(''));
$('credits').onclick=()=>popup(t('Sources & notes','来源与说明'),
  '<p>'+t('Haoyu Qiu, Zhejiang University. The synthetic scenes were created for this research. The paper describes the role of coding assistants.','Haoyu Qiu，浙江大学。合成场景由本项目制作，论文提供了编程助手参与研究的说明。')+'</p>'+
  '<p>'+t('Each benchmark example pairs an input and the original English instruction with the selected output from this study. The Chinese text translates the instruction. Images are displayed without canvas padding.','各组基准示例采用数据集原图、英文原始指令与本研究选定的输出。中文为指令译文，展示时省略画布留白。')+'</p>'+
  '<p><a href="https://huggingface.co/datasets/VisionXLab/C3-Edit/tree/291d92f3e9a030cd6e4235005441f77ff71dd28a">C3-Edit</a> · Zhang et al. · 737, 723, 896, 1187. '+t('Original images belong to their respective owners.','原图归各自权利人所有。')+'</p>'+
  '<p><a href="https://github.com/flare200020/VeriEdit-Bench">VeriEdit-Bench</a> · Wang et al. · svg_0037, chart_0048, web_0261, ppt_0076.</p>'+
  '<p><a href="https://huggingface.co/datasets/PaintBench/PaintBench/tree/6cc83e1eb90d43ead6d8cea62705d15603ac7a15">PaintBench</a> · Xu et al. · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> · paint_0061, paint_0071, paint_0132, paint_0095. '+t('The geometry section also shows cropped views of paint_0046 and paint_0273.','几何测量部分另展示 paint_0046 和 paint_0273 的局部画面。')+'</p>'+
  '<p>'+t('The analysis download includes per-case scores and five scripts for recalculating the summaries. The generation service and full editing programs are excluded.','分析包包含逐题得分与五个统计复算脚本。生成服务和完整编辑程序未包含在内。')+'</p><p>DM Sans · <a href="assets/DM-Sans-OFL.txt">SIL Open Font License</a></p>');
$('paper').onclick=()=>{
  if(hasPaper){ window.open(hasPaper,'_blank','noopener');return }
  const summary=t('PIECE (Precise Image Editing through a Chain of Experiments) adapts the denoising program of a frozen diffusion editor to each request. In each Chain of Experiments (CoE), a coding agent inspects a result, diagnoses local errors and tests a revised program from the same initial noise. It can rearrange features, steer denoiser activations and optimize latents through the decoder.','PIECE（Precise Image Editing through a Chain of Experiments）通过实验链（CoE）实现精确图像编辑。编程智能体针对每条请求单独调整冻结模型的去噪程序，观察结果，定位局部错误，用相同初始噪声测试新程序。可用操作包括重排特征、调整去噪网络激活，以及通过解码器优化潜变量。');
  popup(t('Research overview','论文摘要'),'<p><strong>PIECE — Unlocking Precise Image Editing in Diffusion Models</strong></p><p>'+summary+'</p><p>'+t('The evaluation uses a single 28-step trajectory per full run. Edited pixels cannot re-enter generation and the final decoded image receives no retouching. The 31 December 2026 replay study covers 470 requests across VeriEdit-Bench and PaintBench, with detailed measurements of geometry, color and boundaries.','每次完整实验运行一条 28 步去噪轨迹。禁止将修改后的像素送回生成过程，最终解码后不做修图。2026 年 12 月 31 日的重放实验涵盖 VeriEdit-Bench 与 PaintBench 的 470 条编辑指令，分别考察几何、色彩与边界。')+'</p>');
};

// The gallery can also be opened as a local file or embedded in a Space.
const projectPage=document.querySelector('link[rel="canonical"]').href;
const remoteCatalog=location.protocol==='file:'||location.hostname.endsWith('.hf.space');
if(remoteCatalog){
  all('[data-resource]').forEach(a=>{
    a.href=new URL(a.getAttribute('href'),projectPage);
    a.target='_blank'; a.rel='noopener';
  });
}
// The Space build rewrites asset URLs. Keep repository paths independent.
const heartSource=['docs','assets','heart-input.png'].join('/');
const commands=[
  ['python inference/run.py check',
   'Checks 64 programs across 26 cases. Replaying chart_0003 requires a separate source image.',
   '核验 26 个案例的 64 个程序。重放 chart_0003 需要另行提供原图。'],
  ['python inference/trace.py --compare B017 B018',
   'In C³-Edit 1187, the glass spire and its position pass two checks that previously failed. Preservation still fails.',
   'C³-Edit 第 1187 题中，玻璃尖塔的材质和位置两项检查从未通过变为通过。整体保留检查仍未通过。'],
  ['python piece.py edit --image '+heartSource+' --instruction "Move the yellow heart 146 pixels to the right." --output runs/heart --check-only',
   'Replace the sample with your own 1280 × 960 PNG and change the instruction. This checks the setup without generating an image.',
   '将示例文件换成自己的 1280 × 960 PNG 并修改指令。此命令只检查配置，不会生成图片。']
];
let commandIndex=0;
function setCommand(index){
  commandIndex=index;
  const [text,en,cn]=commands[index];
  $('start-command').textContent=text;
  $('start-note').textContent=t(en,cn);
  all('.start-options button').forEach((btn,i)=>btn.setAttribute('aria-pressed',String(i===index)));
}
all('.start-options button').forEach((btn,i)=>btn.onclick=()=>setCommand(i));
all('.copy-command').forEach(btn=>{
  let timer;
  const code=btn.previousElementSibling;
  btn.onclick=async()=>{
    let ok=false;
    try{
      await navigator.clipboard.writeText(code.textContent);
      ok=true;
    }catch{
      const range=document.createRange(),selection=getSelection();
      range.selectNodeContents(code);
      selection.removeAllRanges(); selection.addRange(range);
      try{ok=document.execCommand('copy')}catch{}
      if(ok)selection.removeAllRanges();
    }
    btn.dataset.feedback=ok?t('Copied','已复制'):t('Copy selected text','请复制选中文字');
    btn.setAttribute('aria-label',btn.dataset.feedback);
    clearTimeout(timer);
    timer=setTimeout(()=>{
      delete btn.dataset.feedback;
      btn.setAttribute('aria-label',btn.title);
    },1900);
  };
});

let catalog=[],activeCase='paint_0046';
const caseTitle=c=>t(c.task_en,c.task_zh);
function previewCase(c){
  const r=c.default;
  activeCase=c.id;
  all('#case-list button').forEach(b=>b.setAttribute('aria-pressed',String(b.value===c.id)));
  $('case-name').textContent=c.id+' / '+r.revision;
  $('case-task').textContent=caseTitle(c);
  $('case-gpus').textContent=c.group+' · '+r.gpus+(r.gpus===1?' GPU':' GPUs');
  $('case-code').href=r.program;
  $('case-request').href=r.request;
  $('case-revisions').hidden=!c.other_revisions.length;
  $('case-revisions').href=r.program.replace('/blob/','/tree/').replace(/\/[^/]+\/program\.py$/,'/');
  for(const [id,url] of [['case-input',c.input],['case-reference',r.reference]]){
    const link=$(id), image=link.querySelector('img');
    link.hidden=!url;
    if(!url){image.removeAttribute('src');link.removeAttribute('href');continue}
    link.href=url;
    // Use same-site assets for fast previews and the exact source URL for downloads.
    image.src=remoteCatalog?url:'assets/'+new URL(url).pathname.split('/').pop();
  }
  const warning=$('case-warning');
  warning.hidden=Boolean(c.input)&&r.status!=='illustrative';
  warning.textContent=!c.input?
    t('Supply the original PNG at ORIGINAL_FORMATTED_PNG. The source and preview are external to this release.',
      '请将 ORIGINAL_FORMATTED_PNG 替换为原始 PNG 的路径。此案例未附原图和预览。'):
    t('Illustrative trial from a paused experiment.','这是一项暂停实验的演示轮。');
  $('case-command').textContent=r.check_argv.join(' ');
}
function filterCases(resetScroll=false){
  if(!catalog.length)return;
  const words=$('finder-search').value.toLowerCase().trim().split(/\s+/);
  const gpu=Number($('finder-gpu').value);
  const matches=catalog.filter(c=>{
    const text=[c.id,c.group,c.task_en,c.task_zh,c.default.revision,...c.tags].join(' ').toLowerCase();
    return (!gpu||gpu===c.default.gpus)&&(!$('finder-bundled').checked||c.input)&&words.every(w=>text.includes(w));
  });
  const list=$('case-list'), previous=list.scrollTop;
  $('finder-count').textContent=matches.length+' / '+catalog.length+t(' cases',' 个案例');
  $('finder-empty').hidden=Boolean(matches.length);
  $('finder-results').hidden=!matches.length;
  list.replaceChildren();
  if(!matches.length)return;
  for(const item of matches){
    const btn=document.createElement('button'), identifier=document.createElement('span');
    btn.value=item.id;
    identifier.textContent=item.id+' · '+item.default.gpus+' GPU'+(item.default.gpus>1?'s':'');
    btn.append(identifier,caseTitle(item));
    btn.onclick=()=>previewCase(item);
    list.append(btn);
  }
  previewCase(resetScroll?matches[0]:matches.find(c=>c.id===activeCase)||matches[0]);
  list.scrollTop=resetScroll?0:previous;
}
function localizeStart(){
  setCommand(commandIndex);
  all('.copy-command').forEach(btn=>{
    btn.title=btn.closest('.skill-panel')?t('Copy prompt','复制提示词'):t('Copy command','复制命令');
    btn.setAttribute('aria-label',btn.title);
  });
  $('finder-search').placeholder=t('Task or ID, e.g. heart','任务或编号，如心形平移');
  label('finder-search','Search by editing task or case ID','搜索编辑任务或案例编号');
  label('finder-gpu','GPU count for generation','实际生成所需 GPU 数量');
  filterCases();
}
$('finder-search').oninput=$('finder-gpu').onchange=$('finder-bundled').onchange=()=>filterCases(true);
$('clear-filters').onclick=()=>{
  $('finder-search').value=$('finder-gpu').value='';
  $('finder-bundled').checked=false;
  filterCases(true);
  $('finder-search').focus();
};
async function loadCatalog(){
  try{
    const response=await fetch(remoteCatalog?new URL('cases.json',projectPage):'cases.json');
    if(!response.ok)return;
    const data=await response.json();
    if(!Array.isArray(data.cases)||!data.cases.length)return;
    catalog=data.cases;
    // Lead with the measured heart example, then keep the catalog's ordering.
    catalog.sort((a,b)=>Number(b.id==='paint_0046')-Number(a.id==='paint_0046'));
    filterCases();
    $('finder-body').hidden=false;
    $('catalog-note').hidden=true;
  }catch{
    catalog=[];
    $('catalog-note').hidden=false;
    $('finder-body').hidden=true;
  }
}
loadCatalog();

function language(){
  document.documentElement.lang=zh?'zh':'en';
  textElements.forEach(el=>el.textContent=zh?el.dataset.zh:el.dataset.en);
  if(hasPaper)$('paper').lastElementChild.textContent=t('Paper','论文');
  for(const id of ['prev','vPrev'])label(id,'Previous scene','上一个场景');
  for(const id of ['next','vNext'])label(id,'Next scene','下一个场景');
  label('expand','View full frame','查看完整画面');
  label('lang','Switch to Chinese','Switch to English');
  $('stage').setAttribute('aria-label',t('Use the arrow keys to change scene and space to pause playback.','按方向键切换场景，空格键暂停或播放。'));
  localizeStart();
  updateCaption();stateUI();renderTrials();renderMeasures();archiveTiles();benchmarks.forEach(renderExamples);
  all('.close').forEach(b=>b.setAttribute('aria-label',t('Close','关闭')));
}
$('lang').onclick=()=>{zh=!zh;language()};
thumbs(); language();
document.addEventListener('visibilitychange',refreshPlayback);
reduce.addEventListener('change',e=>{
 if(e.matches){
   running=false;storyPlay=false;stateUI();schedule();displayTrial(trial);
   benchmarks.forEach(group=>setExamplePhase(group,group.edited,false));
 }
});
const exampleObserver=new IntersectionObserver(entries=>{
  for(const e of entries){
    const group=benchmarks.find(item=>item.photo===e.target);
    group.inView=e.intersectionRatio>=.25;
    scheduleExample(group);
  }
},{threshold:.25});
benchmarks.forEach(group=>exampleObserver.observe(group.photo));
const observer=new IntersectionObserver(entries=>{
  for(const e of entries){
    if(e.target===$('stage')){stageVisible=e.intersectionRatio>=.18;schedule()}
    else{
      traceVisible=e.intersectionRatio>=.36;
      if(traceVisible&&!startedStory){startedStory=true;storyPlay=!reduce.matches;displayTrial(trial)}
      storySchedule();
    }
  }
},{threshold:[0,.18,.36]});
observer.observe($('stage'));observer.observe($('traceImages').parentElement);
schedule();
