import { test, expect } from '@playwright/test'

test.beforeEach(async ({ page }) => {
  await page.addInitScript(()=>{
    Object.defineProperty(crypto,'getRandomValues',{value:(array:Uint32Array)=>array.fill(1)})
  })
})

test('mouse sensitivity scales turns and persists across reloads', async ({ page }) => {
  await page.goto('/?practice')
  const slider=page.getByRole('slider',{name:'Mouse sensitivity'})
  const turn=(movementX:number)=>page.evaluate(x=>{
    window.dispatchEvent(new MouseEvent('mousemove',{movementX:x}))
  },movementX)
  const position=()=>page.locator('#name').evaluate(el=>parseFloat(el.style.left))
  await expect(slider).toHaveValue('100')
  await page.click('#play')
  await expect(slider).toBeHidden()
  await turn(80)
  await expect.poll(position).toBeLessThan(45)
  await page.keyboard.press('Escape')
  await slider.click()
  await slider.fill('200')
  await expect(page.locator('output')).toHaveText('200%')
  await page.click('#play')
  await expect(slider).toBeHidden()
  await turn(-40)
  await expect.poll(position).toBeCloseTo(50)
  await page.reload()
  await expect(slider).toHaveValue('200')
})

test('fire charged arrows, respawn, move, reset, and pause', async ({ page }) => {
  await page.goto('/?practice')
  await page.getByRole('button', {name:'Click to play'}).click()
  const menu=page.locator('#menu')
  const tag=page.locator('#name')
  await expect(menu).toBeHidden()
  const origin = await tag.evaluate(el=>el.style.left)
  await page.evaluate(()=>window.dispatchEvent(new MouseEvent('mousemove',{movementY:-19})))
  let health=20
  for(let i=0;i<4 && health>0;i++){
    await page.mouse.down({button:'right'})
    await page.waitForTimeout(1450)
    await page.mouse.up({button:'right'})
    await expect(tag).not.toContainText('Bot '+health+' ')
    const after=Number((await tag.textContent())!.split(/\s+/)[1])
    expect(after).toBeGreaterThanOrEqual(Math.max(0,health-10))
    expect(after).toBeLessThanOrEqual(Math.max(0,health-6))
    health=after
  }
  expect(health).toBe(0)
  await page.keyboard.down('d')
  await page.waitForFunction(()=>{
    const tag=document.getElementById('name')!
    return tag.hidden && parseFloat(tag.style.left)<49
  },null,{timeout:1500})
  await page.keyboard.up('d')
  await expect(tag).toContainText('Bot 20')
  await expect(menu).toBeHidden()
  expect(await tag.evaluate(el=>parseFloat(el.style.left))).toBeLessThan(49)
  await page.keyboard.press('r')
  expect(await tag.evaluate(el=>el.style.left)).not.toBe(origin)
  await page.keyboard.press('Escape')
  await expect(page.getByRole('button',{name:'Resume'})).toBeVisible()
  await page.getByRole('button',{name:'Restart'}).click()
  await expect(menu).toBeHidden()
  await expect.poll(()=>tag.evaluate(el=>el.style.left)).toBe(origin)
})

test('trained archer attacks, wins, and resets for a rematch', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button',{name:'Click to play'}).click()
  const health=page.getByRole('meter')
  await expect(health).toHaveAttribute('aria-valuenow','20')
  await expect(page.locator('#name')).not.toHaveCSS('left','480px')
  await expect(health).not.toHaveAttribute('aria-valuenow','20')
  await expect(page.getByText('You lost')).toBeVisible({timeout:18000})
  await expect(page.locator('#score')).toHaveText('You 0 / 1 Bot')
  await page.getByRole('button',{name:'Rematch'}).click()
  await expect(health).toHaveAttribute('aria-valuenow','20')
  await expect(page.locator('#menu')).toBeHidden()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('button',{name:'Resume'})).toBeVisible()
})
