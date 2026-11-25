#!/usr/bin/env python3
import os, time, shutil, socket
import psutil
from flask import Flask, jsonify, render_template_string
app = Flask(__name__)
PAGE = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="dark"><title>Pi Status</title><style>
:root{font-family:system-ui,sans-serif;color:#e8edf5;background:#10151d}*{box-sizing:border-box}body{margin:0;padding:24px;max-width:1100px;margin-inline:auto}header{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:24px}h1{font-size:1.7rem;margin:0}.muted,.label,.sub,footer{color:#9eacbd}.muted,.sub,footer{font-size:.88rem}.pill{border:1px solid #345c48;color:#9ce5b4;background:#183126;border-radius:999px;padding:6px 11px;font-size:.85rem}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}.card{background:#19212c;border:1px solid #2a3544;border-radius:16px;padding:18px;min-height:145px}.value{font-size:1.8rem;font-weight:700;margin:9px 0}.track{height:8px;background:#303b4a;border-radius:99px;overflow:hidden;margin-top:12px}.bar{height:100%;width:0;background:#72b7ff;transition:width .3s}.error{color:#ffb0a8}footer{margin-top:22px}@media(max-width:500px){body{padding:15px}.value{font-size:1.5rem}}</style></head><body>
<header><div><h1>Raspberry Pi 상태</h1><div class="muted" id="host">상태를 불러오는 중...</div></div><span class="pill" id="status">● 연결 중</span></header>
<div class="grid">
<section class="card"><div class="label">CPU 사용률</div><div class="value" id="cpu">—</div><div class="track"><div class="bar" id="cpu-bar"></div></div><div class="sub" id="load">부하 평균: —</div></section>
<section class="card"><div class="label">CPU 온도</div><div class="value" id="temp">—</div><div class="sub">센서 접근이 불가능하면 표시되지 않을 수 있습니다.</div></section>
<section class="card"><div class="label">메모리</div><div class="value" id="mem">—</div><div class="track"><div class="bar" id="mem-bar"></div></div><div class="sub" id="mem-sub">—</div></section>
<section class="card"><div class="label">디스크 (/)</div><div class="value" id="disk">—</div><div class="track"><div class="bar" id="disk-bar"></div></div><div class="sub" id="disk-sub">—</div></section>
<section class="card"><div class="label">가동 시간</div><div class="value" id="uptime">—</div><div class="sub" id="boot">부팅 시각: —</div></section>
<section class="card"><div class="label">네트워크 누적량</div><div class="value" id="network">—</div><div class="sub">수신 / 송신 누적량</div></section></div>
<footer>5초마다 자동 갱신 · <span id="updated">아직 갱신되지 않음</span><br>이 페이지는 Tailscale 네트워크 전용입니다.</footer>
<script>
const $=id=>document.getElementById(id);function bytes(n){const u=['B','KB','MB','GB','TB'];let i=0;while(n>=1024&&i<u.length-1){n/=1024;i++}return n.toFixed(i?1:0)+' '+u[i]}function bar(id,v){$(id).style.width=Math.max(0,Math.min(100,v))+'%'}
async function update(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);const d=await r.json();$('status').textContent='● 정상 연결';$('status').className='pill';$('host').textContent=d.hostname+' · '+d.platform;$('cpu').textContent=d.cpu_percent.toFixed(1)+'%';bar('cpu-bar',d.cpu_percent);$('load').textContent='부하 평균(1/5/15분): '+d.load.join(' / ');$('temp').textContent=d.temperature_c===null?'측정 불가':d.temperature_c.toFixed(1)+' °C';$('mem').textContent=d.memory.percent.toFixed(1)+'%';bar('mem-bar',d.memory.percent);$('mem-sub').textContent=bytes(d.memory.used)+' / '+bytes(d.memory.total)+' · 여유 '+bytes(d.memory.available);$('disk').textContent=d.disk.percent.toFixed(1)+'%';bar('disk-bar',d.disk.percent);$('disk-sub').textContent=bytes(d.disk.used)+' / '+bytes(d.disk.total)+' · 여유 '+bytes(d.disk.free);$('uptime').textContent=d.uptime;$('boot').textContent='부팅 시각: '+d.boot_time;$('network').textContent='↓ '+bytes(d.network.bytes_recv)+' / ↑ '+bytes(d.network.bytes_sent);$('updated').textContent='마지막 갱신: '+new Date().toLocaleTimeString()}catch(e){$('status').textContent='● 연결 오류';$('status').className='pill error';$('updated').textContent='갱신 실패: '+e.message}}update();setInterval(update,5000);
</script></body></html>'''
def temperature():
    try:
        for entries in psutil.sensors_temperatures().values():
            vals=[float(x.current) for x in entries if x.current is not None]
            if vals: return max(vals)
    except (AttributeError,OSError,PermissionError): pass
    try:
        n=float(open('/sys/class/thermal/thermal_zone0/temp').read().strip())
        return n/1000 if n>1000 else n
    except (OSError,ValueError): return None
def uptime(seconds):
    s=max(0,int(seconds)); d,s=divmod(s,86400); h,s=divmod(s,3600); m=s//60
    return (f'{d}일 ' if d else '')+(f'{h}시간 ' if h or d else '')+f'{m}분'
@app.get('/')
def index(): return render_template_string(PAGE)
@app.get('/api/status')
def status():
    vm=psutil.virtual_memory(); du=shutil.disk_usage('/'); net=psutil.net_io_counters(); boot=psutil.boot_time()
    try: load=[round(x,2) for x in os.getloadavg()]
    except (AttributeError,OSError): load=[0,0,0]
    u=os.uname()
    return jsonify(hostname=socket.gethostname(),platform=f'{u.sysname} {u.release}',cpu_percent=psutil.cpu_percent(interval=.15),temperature_c=temperature(),load=load,memory=dict(total=vm.total,used=vm.used,available=vm.available,percent=vm.percent),disk=dict(total=du.total,used=du.used,free=du.free,percent=round(du.used/du.total*100,1) if du.total else 0),uptime=uptime(time.time()-boot),boot_time=time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(boot)),network=dict(bytes_sent=net.bytes_sent,bytes_recv=net.bytes_recv))
if __name__=='__main__': app.run(host=os.environ.get('HOST','127.0.0.1'),port=int(os.environ.get('PORT','8765')),debug=False,threaded=True)
