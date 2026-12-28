"""从项目根目录执行 python scripts/demo_day13.py，浏览器打开 /demo。"""
import os
import sys
from pathlib import Path

os.environ["LLM_BACKEND"] = "mock"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import main
import uvicorn

PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>校园社群 · 联调演示</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#102d32;color:white;font:16px/1.5 system-ui;
height:100dvh;display:grid;grid-template-rows:auto 1fr auto}
header,footer{padding:12px 3vw;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
button,a{background:#ffda99;color:#102d32;border:0;padding:8px 16px;border-radius:8px;font:inherit;cursor:pointer}
button:disabled{opacity:.6}strong{margin-right:auto}iframe{width:100%;height:100%;border:0;display:block;margin:auto;background:white}
main{min-height:0;background:#294c51}footer{min-height:100px;font-size:clamp(16px,1.5vw,24px)}
#stage{color:#ffda99}#caption{flex:1;min-width:240px}progress{width:100%;height:5px;accent-color:#ffda99}
</style>
<header><strong>校园社群 · 离线联调</strong><span id="clock">00:00 / 03:20</span>
<button id="play">播放演示</button><button id="record">录制当前标签页</button>
<a id="save" hidden>保存录像</a></header>
<main><iframe title="实际运行的社群页面" src="/"></iframe></main>
<footer><b id="stage">准备就绪</b><span id="caption">可直接播放，或在录制时只选择当前标签页。全程使用模拟身份和离线规则，不录声音。</span>
<progress max="200" value="0"></progress></footer>
<script>
const $=s=>document.querySelector(s), frame=$('iframe'), el=s=>frame.contentDocument.querySelector(s);
const sleep=ms=>new Promise(done=>setTimeout(done,ms));
async function until(test){
  for(let i=0;i<100;i++){if(test())return;await sleep(100)}
  throw Error('页面未按预期更新，请确认服务正常并重新演示');
}
function write(selector,value){
  const field=el(selector);
  field.value=value;
  field.dispatchEvent(new Event('input',{bubbles:true}));
}
function reveal(selector){el(selector).scrollIntoView({block:'center'})}
async function enter(uid){
  el('#who').click();
  write('#uid',uid);
  el('#login').requestSubmit();
  await until(()=>el('#who').textContent.includes(uid)&&el('#recs article'));
  reveal('#recs article');
}
async function submit(approved){
  el('#publish').requestSubmit();
  await until(()=>el('#feedback').classList.contains(approved?'ok':'bad')&&!el('#txt').disabled);
  reveal('#feedback');
}
const steps=[
  [0,'项目目标','在校园社群里，一条帖子通过审核后如何推荐给其他人？我们用两位演示用户走一遍。'],
  [14,'数据范围','数据由课程脚本合成，共有 320 位用户、60 条原始内容和 5,290 条互动。这里使用离线审核。'],
  [29,'个性化推荐','以 u0218 进入，先排除已互动的内容，再用 ItemKNN 为剩余候选打分。',()=>enter('u0218')],
  [45,'核验理由','用户收藏过内容 30。它与内容 35 有 72 位共同互动用户，相似度约为 0.7385。总分还包括其他邻居的贡献。'],
  [62,'调整条数','将推荐条数改成 5。服务启动时批量计算分数，按用户和条数缓存响应。',async()=>{
    el('#k').value='5';el('#k').dispatchEvent(new Event('change'));
    await until(()=>frame.contentDocument.querySelectorAll('#recs article').length===5);
    reveal('#recs article');
  }],
  [76,'提交广告样例','先测试包含代写和联系方式的内容，检查系统能否指出原文证据。',()=>{
    el('nav [data-view=write]').click();write('#txt','专业代写论文，加微信联系。');reveal('#txt');
  }],
  [89,'审核拦截','这条广告被拦截。证据来自输入原文，草稿仍然保留。离线规则给出的置信度不能当作真实模型准确率。',()=>submit(false)],
  [105,'修改草稿','将草稿修改为自习邀请。旧提示消失，当前发布者仍是 u0218。',()=>{write('#txt','今晚七点去图书馆自习，有人一起吗？');reveal('#txt')}],
  [117,'通过审核','审核通过后产生帖子编号，同时清空旧推荐缓存。新帖保存在当前服务进程中。',()=>submit(true)],
  [132,'切换用户','换到已看过全部原始内容的 u0001。新帖按发布时间展示，没有虚构的协同过滤分数。',async()=>{
    await enter('u0001');await until(()=>el('#recs .new'));reveal('#recs .new');
  }],
  [149,'审核记录','对比两次审核。通过的帖子有编号，被拦截的广告保留了证据片段。',async()=>{
    el('nav [data-view=audit]').click();await until(()=>el('#logs article'));reveal('#logs');
  }],
  [164,'窄屏筛选','切换为窄屏布局，只看最近 15 条记录中的已拦截内容。',()=>{
    frame.style.width='min(390px,100%)';el('[data-filter=bad]').click();reveal('#logs');
  }],
  [179,'实验结论','五次划分中，ItemKNN 平均 P@10 为 21.19%。重排后类别更多，但 P@10 降到 19.46%，所以网页保留原排序。',async()=>{
    frame.style.width='100%';await enter('u0218');
  }],
  [193,'验证结果','两个版本的 6,400 组响应一致。审核测试与推荐实验可以从仓库脚本复现。']
];
const fmt=n=>String(Math.floor(n/60)).padStart(2,'0')+':'+String(n%60).padStart(2,'0');
async function run(record){
  let stream,rec,timer;
  $('#play').disabled=$('#record').disabled=true;
  try{
    if(record){
      if(!navigator.mediaDevices?.getDisplayMedia||!window.MediaRecorder)throw Error('此浏览器不支持标签页录制，请使用播放演示');
      stream=await navigator.mediaDevices.getDisplayMedia({video:{displaySurface:'browser'},audio:false,preferCurrentTab:true});
      const track=stream.getVideoTracks()[0];
      if(track.getSettings().displaySurface!=='browser')throw Error('请仅选择当前浏览器标签页');
      const chunks=[];
      rec=new MediaRecorder(stream,{mimeType:'video/webm',videoBitsPerSecond:2500000});
      rec.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
      rec.onstop=()=>{
        const link=$('#save');
        if(link.href)URL.revokeObjectURL(link.href);
        link.href=URL.createObjectURL(new Blob(chunks,{type:'video/webm'}));
        link.download='campus-demo.webm';link.hidden=false;
      };
    }
    frame.style.width='100%';
    await new Promise(resolve=>{frame.onload=resolve;frame.src='/'});
    await until(()=>el('#stat span'));
    rec?.start(1000);
    const start=performance.now();
    timer=setInterval(()=>{
      const t=Math.min(200,Math.floor((performance.now()-start)/1000));
      $('#clock').textContent=fmt(t)+' / 03:20';$('progress').value=t;
    },250);
    for(const [at,title,caption,act] of steps){
      await sleep(Math.max(0,start+at*1000-performance.now()));
      $('#stage').textContent=title;$('#caption').textContent=caption;
      if(act)await act();
    }
    await sleep(Math.max(0,start+200000-performance.now()));
    $('#clock').textContent='03:20 / 03:20';$('progress').value=200;
    $('#stage').textContent='演示结束';
  }catch(e){$('#stage').textContent='已停止';$('#caption').textContent=e.message}
  finally{
    clearInterval(timer);
    if(rec?.state==='recording')rec.stop();
    stream?.getTracks().forEach(t=>t.stop());
    $('#play').disabled=$('#record').disabled=false;
  }
}
$('#play').onclick=()=>run(false);
$('#record').onclick=()=>run(true);
</script></html>"""


@main.app.get("/demo", response_class=main.HTMLResponse, include_in_schema=False)
def demo():
    return PAGE


if __name__ == "__main__":
    uvicorn.run(main.app, host="127.0.0.1", port=8013)
