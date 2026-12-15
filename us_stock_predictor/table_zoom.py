# -*- coding: utf-8 -*-
"""通用表格缩放（v8.6）。

模型/股票会越来越多，报告表格列数随之增长。本模块提供一段自包含 CSS+JS，
由 pipeline 在批次末尾自动注入到每个报告页：脚本扫描页面上**所有 <table>**，
为每个表格在其滚动容器顶部生成「－ / ＋ / 重置」工具条，各表独立缩放
（Chromium `zoom`，范围 60%–240%），放大后可横向拖动。

- 纯前端、只改显示大小，不触碰任何数据/选模结果；
- 幂等：同一页面只注入一次（MARK 标记）；
- 新增报告页无需额外改动，pipeline 的 glob 循环会自动覆盖。
"""

MARK = "<!--tablezoom:v1-->"

_CSS = """
.tzbar{display:flex;align-items:center;flex-wrap:wrap;gap:4px;margin:0 0 6px;padding:4px 6px;background:#f3f6fb;border:1px solid #e0e7f1;border-radius:6px;font-size:12px}
.tzlab{color:#666;margin-right:4px}
.tzbtn{background:#eef2f8;border:1px solid #cfd9ea;border-radius:5px;padding:2px 12px;font-family:inherit;font-size:13px;cursor:pointer;color:#1f4e9c;margin:0 2px}
.tzbtn:hover{background:#e0e8f4}
.tzhint{color:#99a;margin-left:4px}
.tzscroll{overflow-x:auto !important}
"""

_JS = """
(function(){
  function addZoom(table){
    if(table.getAttribute('data-tzdone')) return;
    var box=table.closest?table.closest('.tablewrap'):null;
    if(!box){box=table.parentElement; if(box) box.className+=' tzscroll';}
    if(!box) return;
    if(box.getElementsByClassName('tzbar').length) return;
    var bar=document.createElement('div'); bar.className='tzbar';
    bar.innerHTML="<span class='tzlab'>表格缩放：</span>"+
      "<button type='button' class='tzbtn' data-z='-1'>－</button>"+
      "<button type='button' class='tzbtn' data-z='1'>＋</button>"+
      "<button type='button' class='tzbtn' data-z='0'>重置</button>"+
      "<span class='tzhint'>放大后可横向拖动查看</span>";
    var z=100;
    bar.addEventListener('click',function(e){
      var t=e.target, b=(t&&t.closest)?t.closest('button.tzbtn'):null; if(!b) return;
      var d=parseInt(b.getAttribute('data-z'),10);
      if(d===0){z=100;}else{z=Math.max(60,Math.min(240,z+d*15));}
      table.style.zoom=(z/100);
    });
    table.setAttribute('data-tzdone','1');
    box.insertBefore(bar,box.firstChild);
  }
  function init(){var ts=document.querySelectorAll('table'); for(var i=0;i<ts.length;i++) addZoom(ts[i]);}
  if(document.readyState==='loading'){document.addEventListener('DOMContentLoaded',init);}else{init();}
})();
"""

SNIPPET = ("<style>" + _CSS + "</style>"
           "<script>" + _JS + "</script>" + MARK)


def inject(html: str) -> str:
    """对完整 HTML 页面幂等注入表格缩放片段；非完整页面原样返回。"""
    if MARK in html or "</body>" not in html:
        return html
    return html.replace("</body>", SNIPPET + "</body>", 1)
