import { test, expect } from '@playwright/test'

declare global {
  interface Window {
    duel: { memory:WebAssembly.Memory, snapshot():number, reset(seed:number):void, policy_ptr():number, policy_len():number, configure_bot(arrowVision:number,aim:number,bow:number,cooldownTicks:number,aimCenter:number):void }
    botSettings: number[]
  }
}

test.beforeEach(async ({ page }) => {
  await page.addInitScript(()=>{
    let locked:Element|null=null
    function setPointerLock(element:Element|null){
      locked=element
      document.dispatchEvent(new Event('pointerlockchange'))
    }
    Element.prototype.requestPointerLock=async function(){setPointerLock(this)}
    document.exitPointerLock=()=>setPointerLock(null)
    Object.defineProperty(document,'pointerLockElement',{get:()=>locked})
    const instantiate=WebAssembly.instantiateStreaming
    WebAssembly.instantiateStreaming=async (...args)=>{
      const {module,instance}=await instantiate(...args)
      const exports={...instance.exports}
      window.duel=exports as unknown as typeof window.duel
      const {configure_bot}=window.duel
      window.botSettings=[1,1,1,0,0]
      window.duel.configure_bot=(arrowVision,aim,bow,cooldownTicks,aimCenter)=>{
        window.botSettings=[arrowVision,aim,bow,cooldownTicks,aimCenter]
        configure_bot(arrowVision,aim,bow,cooldownTicks,aimCenter)
      }
      return {module,instance:{exports}}
    }
  })
})

test('mouse sensitivity scales turns and persists across reloads', async ({ page }) => {
  await page.clock.install({time:0})
  await page.clock.pauseAt(10000)
  await page.goto('/')
  const controls=page.getByRole('button',{name:'Controls'})
  const back=page.getByRole('button',{name:'Back'})
  const slider=page.getByRole('slider',{name:'Mouse sensitivity'})
  const turn=(movementX:number)=>page.evaluate(x=>{
    window.dispatchEvent(new MouseEvent('mousemove',{movementX:x}))
  },movementX)
  const position=()=>page.locator('#name').evaluate(el=>parseFloat(el.style.left))
  await controls.click()
  await expect(slider).toHaveValue('100')
  await back.click()
  await page.click('#play')
  await expect(slider).toBeHidden()
  await turn(80)
  await page.clock.runFor(16)
  await expect.poll(position).toBeLessThan(45)
  await page.keyboard.press('Escape')
  await controls.click()
  await slider.fill('200')
  await expect(page.locator('output')).toHaveText('200%')
  await page.keyboard.press('Escape')
  await page.click('#play')
  await expect(slider).toBeHidden()
  await turn(-40)
  await page.clock.runFor(16)
  await expect.poll(position).toBeCloseTo(50)
  await page.reload()
  await controls.click()
  await expect(slider).toHaveValue('200')
})

test('move, pause, and resume a duel', async ({ page }) => {
  await page.clock.install({time:0})
  await page.clock.pauseAt(10000)
  await page.goto('/')
  const tag=page.locator('#name')
  const position=()=>page.evaluate(()=>{
    const {memory,snapshot}=window.duel
    return new Float32Array(memory.buffer,snapshot(),1)[0]
  })
  await page.getByRole('button',{name:'Play'}).click()
  await expect(page.locator('#menu')).toBeHidden()
  await expect(tag).toHaveText('Terminator')
  await page.clock.runFor(16)
  await expect(tag.getByRole('meter')).toHaveAttribute('aria-valuenow','20')
  const start=await position()
  await page.keyboard.down('d')
  await page.clock.runFor(400)
  await page.keyboard.up('d')
  const moved=await position()
  expect(moved).toBeGreaterThan(start)
  await page.keyboard.press('Escape')
  await expect(page.getByRole('heading',{name:'Paused'})).toBeVisible()
  await page.getByRole('button',{name:'Resume'}).click()
  await expect(page.locator('#menu')).toBeHidden()
  expect(await position()).toBe(moved)
})

test('a loss keeps focus and health visible until the next duel starts automatically', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button',{name:'Play'}).click()
  const health=page.getByRole('meter',{name:'Your health'})
  await expect(health).toHaveAttribute('aria-valuenow','20')
  await page.evaluate(()=>{
    const {memory,snapshot,reset}=window.duel
    window.duel.snapshot=()=>{
      const ptr=snapshot()
      new Float32Array(memory.buffer,ptr,4)[3]=0
      return ptr
    }
    window.duel.reset=seed=>{
      window.duel.snapshot=snapshot
      reset(seed)
    }
  })
  const result=page.getByText('You lost')
  await expect(result).toBeVisible()
  await expect(page.locator('#menu')).toBeHidden()
  await expect(health).toBeVisible()
  await expect(health).toHaveAttribute('aria-valuenow','0')
  await expect(page.locator('#aim')).toBeHidden()
  expect(await page.evaluate(()=>document.pointerLockElement===document.querySelector('canvas'))).toBe(true)
  await page.evaluate(()=>window.dispatchEvent(new MouseEvent('mousemove',{movementX:1200})))
  await expect(page.locator('#name')).toBeHidden()
  await expect(result).toBeHidden({timeout:3000})
  await expect(health).toHaveAttribute('aria-valuenow','20')
  await expect(page.locator('#aim')).toBeVisible()
  await expect(page.locator('#menu')).toBeHidden()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('button',{name:'Resume'})).toBeVisible()
})

test('difficulty adjusts the same champion and starts a fresh duel', async ({page})=>{
  await page.goto('/')
  const easy=page.getByRole('radio',{name:'Easy'})
  const medium=page.getByRole('radio',{name:'Medium'})
  const hard=page.getByRole('radio',{name:'Hard'})
  const policy=()=>page.evaluate(async ()=>{
    const {memory,policy_ptr,policy_len}=window.duel
    const bytes=new Uint8Array(memory.buffer,policy_ptr(),policy_len())
    return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)))
  })
  await expect(easy).toBeChecked()
  await expect(page.locator('#play')).toBeEnabled()
  const champion=await policy()
  const easySettings=await page.evaluate(()=>window.botSettings)
  await medium.check()
  expect(await policy()).toEqual(champion)
  const mediumSettings=await page.evaluate(()=>window.botSettings)
  expect(easySettings).toEqual([0,2,.45,40,.65])
  expect(mediumSettings).toEqual([.5,.55,.06,2,.25])
  await page.keyboard.press('Enter')
  await expect(page.locator('#menu')).toBeHidden()
  await page.keyboard.press('Escape')
  await expect(medium).toBeChecked()
  await expect(page.locator('#play')).toHaveText('Resume')
  await hard.check()
  await expect(page.locator('#play')).toHaveText('Play')
  expect(await policy()).toEqual(champion)
  expect(await page.evaluate(()=>window.botSettings)).toEqual([1,1,1,0,0])
  await easy.check()
  expect(await page.evaluate(()=>window.botSettings)).toEqual(easySettings)
  await hard.check()
  await page.reload()
  await expect(easy).toBeChecked()
  await page.goto('/?bots')
  await expect(page.locator('#play')).toBeEnabled()
  await expect(page.getByRole('radiogroup')).toHaveCount(0)
  expect(await policy()).toEqual(champion)
  expect(await page.evaluate(()=>window.botSettings)).toEqual([1,1,1,0,0])
})

test('only ?bots enables the full roster', async ({page})=>{
  const rosters:string[]=[]
  page.on('request',request=>{
    if(request.url().endsWith('/bots.bin')) rosters.push(request.url())
  })
  await page.goto('/?bot=2')
  await expect(page.getByRole('button',{name:'Play'})).toBeEnabled()
  await expect(page.locator('#roster')).toBeHidden()
  expect(rosters).toHaveLength(0)
  await page.goto('/?bots')
  const choices=page.locator('#choices button')
  await expect(choices).toHaveCount(16)
  expect(rosters).toHaveLength(1)
  await choices.first().click()
  await page.keyboard.press('ArrowLeft')
  await expect(choices.last()).toHaveAttribute('aria-pressed','true')
  await expect(page.locator('#play')).toHaveText('Play against Bot 15')
  await page.keyboard.press('ArrowRight')
  await expect(choices.first()).toHaveAttribute('aria-pressed','true')
  await expect(page).toHaveURL(/\?bots$/)
  await expect(page.getByRole('checkbox')).toHaveCount(0)
})

test('local roster previews leave the default roster alone', async ({page})=>{
  await page.route('**/rosters/pilot.bin',async route=>{
    const response=await route.fetch({url:new URL('/bots.bin',route.request().url()).href})
    await route.fulfill({response})
  })
  await page.goto('/?bots=pilot')
  const choices=page.locator('#choices button')
  await expect(choices).toHaveCount(16)
  await choices.last().click()
  await page.keyboard.press('ArrowRight')
  await expect(choices.first()).toHaveAttribute('aria-pressed','true')
  await expect(page.locator('#identity')).toHaveText('pilot Bot 0')
})
