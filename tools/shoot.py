"""无头浏览器截图：shoot.py 输出目录 [--mobile] hash[@步骤|spots|spotN|light:xx|yaw:弧度|zoom:倍数] ...
每个目标一个页面并行，等模型就位、亮相动作走完再截。"""
import asyncio
import os
import sys
from playwright.async_api import async_playwright

URL = "http://localhost:8449/"
# 页面不用指针锁定，仍按约定注入模拟，保证绝不影响真实鼠标
LOCK = """(() => { let el = null; const fire = () => setTimeout(() => document.dispatchEvent(new Event('pointerlockchange')));
Object.defineProperty(Document.prototype, 'pointerLockElement', { configurable: true, get: () => el });
Element.prototype.requestPointerLock = function () { el = this; fire(); return Promise.resolve(); };
Document.prototype.exitPointerLock = function () { if (el) { el = null; fire(); } }; })()"""


async def one(b, out, spec, mobile, sem):
    async with sem:
        tag, _, act = spec.partition("@")
        size = {"width": 390, "height": 844} if mobile else {"width": 1600, "height": 900}
        c = await b.new_context(viewport=size, device_scale_factor=2 if mobile else 1, has_touch=mobile)
        p = await c.new_page()
        await p.add_init_script(LOCK)
        logs = []
        p.on("console", lambda m: logs.append(m.text) if m.type in ("error", "warning") else None)
        p.on("pageerror", lambda e: logs.append("PAGEERR " + str(e)))
        await p.goto(URL + "#" + tag)
        await p.wait_for_function("window.__stage && !document.querySelector('#loading').classList.contains('show') && window.__stage.stage.turntable.children.length", timeout=40000, polling=300)
        await p.evaluate("""a => { const {stage,state,setSpots,openSpot,setStep}=window.__stage; const run=n=>{for(let i=0;i<n;i++)stage.step(.05)};
          run(70); stage.rig.auto=false; stage.rig.hold=1e9;
          for (const x of a.split(',').filter(Boolean)) {
            if (/^[1-4]$/.test(x)) setStep(+x);
            else if (x==='spots') setSpots(true);
            else if (/^spot\\d/.test(x)) { setSpots(true); openSpot(+x.slice(4)); }
            else if (x.startsWith('light:')) document.querySelector(`[data-light=${x.slice(6)}]`).click();
            else if (x.startsWith('yaw:')) stage.rig.goalYaw=+x.slice(4);
            else if (x.startsWith('zoom:')) stage.rig.goalDist*=+x.slice(5);
            else if (x.startsWith('y:')) stage.rig.goalTarget.y=+x.slice(2);
          } run(60); }""", act)
        await p.wait_for_timeout(900)
        f = os.path.join(out, spec.replace("/", "_").replace(":", "").replace("@", "-").replace(",", "+") + (".m" if mobile else "") + ".png")
        await p.screenshot(path=f)
        info = await p.evaluate("(()=>{const i=window.__stage.stage.renderer.info;const g=window.__stage.stage.renderer.getContext(),x=g.getExtension('WEBGL_debug_renderer_info');return [g.getParameter(x.UNMASKED_RENDERER_WEBGL).slice(0,50),i.memory.textures]})()")
        print(spec, info, [x for x in logs if "GPU stall" not in x][:6], flush=True)
        await c.close()


async def main():
    a = sys.argv[1:]
    mobile = "--mobile" in a
    a = [x for x in a if x != "--mobile"]
    os.makedirs(a[0], exist_ok=True)
    async with async_playwright() as pw:
        b = await pw.chromium.launch(channel="chrome", headless=True, args=["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"])
        sem = asyncio.Semaphore(4)
        r = await asyncio.gather(*[one(b, a[0], s, mobile, sem) for s in a[1:]], return_exceptions=True)
        for s, e in zip(a[1:], r):
            if e:
                print("FAIL", s, repr(e)[:400])
        await b.close()

asyncio.run(main())
