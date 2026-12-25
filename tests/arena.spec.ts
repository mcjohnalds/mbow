import { test, expect } from '@playwright/test'
import { Mesh, Scene, Vector3 } from 'three'
import { arena } from '../web/arena'
import { Grid } from '../web/blocks'

test('adjacent leaf blocks keep one shared interior face', () => {
  const grid = new Grid()
  grid.set(0,0,0,0x286f51,'leaves')
  grid.set(1,0,0,0x286f51,'leaves')
  const leaves = grid.build().children[0] as Mesh
  expect(leaves.geometry.getAttribute('position').count / 4).toBe(11)
})

test('world faces are unique unit squares on the integer grid', () => {
  const scene = new Scene()
  arena(scene)
  scene.updateMatrixWorld()
  const faces = new Set<string>()
  scene.traverse(mesh => {
    if (!(mesh instanceof Mesh)) return
    const positions = mesh.geometry.getAttribute('position')
    for (let i=0; i<positions.count; i+=4) {
      const corners = [0,1,2,3].map(j=>new Vector3().fromBufferAttribute(positions,i+j).applyMatrix4(mesh.matrixWorld))
      const points = corners.map(p=>p.toArray().join(','))
      const key = points.sort().join('/')
      if (faces.has(key)) throw new Error('Duplicate face '+key)
      faces.add(key)
      if (new Set(points).size!==4 || corners.some((p,j)=>!p.toArray().every(Number.isInteger) || p.distanceToSquared(corners[(j+1)%4])!==1)) {
        throw new Error('Invalid block face '+key)
      }
    }
  })
  expect(faces.size).toBeGreaterThan(0)
})
