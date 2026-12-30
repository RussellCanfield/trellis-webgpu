import * as T from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { parents, type CharacterRig } from './rig'
import type { Asset } from './geometry'

type Mode = 'paint' | 'clay' | 'wire'

/** Render only on interaction, resize or explicit turntable playback. */
export function createViewer(canvas: HTMLCanvasElement, axis: HTMLCanvasElement) {
  const renderer = new T.WebGLRenderer({ canvas, alpha: true, antialias: true })
  const camera = new T.PerspectiveCamera(32, 1, 0.01, 80)
  const scene = new T.Scene()
  const controls = new OrbitControls(camera, canvas)
  controls.minDistance = 0.3
  controls.maxDistance = 14
  controls.autoRotateSpeed = 2
  const room = new RoomEnvironment()
  const pmrem = new T.PMREMGenerator(renderer)
  scene.environment = pmrem.fromScene(room).texture
  scene.environmentIntensity = 0.6
  pmrem.dispose()
  room.dispose()
  const clay = new T.MeshStandardMaterial({ color: 0xc6cedd, roughness: 0.65, side: T.DoubleSide })
  const wire = new T.MeshBasicMaterial({ color: 0x364993, wireframe: true })
  const materials: Record<Mode, T.Material | T.Material[]> = { paint: clay, clay, wire }
  const stage = new T.Group()
  let object: T.Mesh = new T.Mesh(new T.BufferGeometry(), clay)
  let shading: Mode = 'paint'
  scene.add(stage)
  stage.add(object)
  const key = new T.DirectionalLight(0xfff6ee, 2)
  key.position.set(-2, 4, 3)
  const rim = new T.DirectionalLight(0xcde1ff, 2.25)
  rim.position.set(3, 3, -4)
  scene.add(key, rim, new T.HemisphereLight(0xffffff, 0xe5e6ed, 0.8))

  // An antialiased floor grid, fading to the horizon. The soft contact
  // shadow belongs to the view only and is never included in the GLB.
  const floor = new T.Mesh(
    new T.PlaneGeometry(30, 30),
    new T.ShaderMaterial({
      uniforms: { dark: { value: 0 }, grid: { value: 1 }, footprint: { value: new T.Vector2(1, 1) } },
      transparent: true,
      depthWrite: false,
      vertexShader: `varying vec2 p;
    void main(){ p=position.xy; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
      fragmentShader: `varying vec2 p; uniform float dark; uniform float grid; uniform vec2 footprint;
    void main(){
      vec2 q=p*5.;
      vec2 l=abs(fract(q-.5)-.5)/max(fwidth(q),vec2(.00001));
      float line=1.-min(min(l.x,l.y),1.);
      float fade=1.-smoothstep(1.,5.,length(p));
      float d=length(p/footprint);
      float shade=.16*exp(-3.*d*d)+.14*exp(-12.*d*d);
      vec3 ink=mix(vec3(.12,.19,.32),vec3(.66,.75,.94),dark);
      gl_FragColor=vec4(mix(ink,vec3(0.),dark*min(1.,shade*6.)),shade+line*fade*.11*grid);
    }`,
    }),
  )
  floor.rotation.x = -Math.PI / 2
  scene.add(floor)

  const ctx = axis.getContext('2d')!
  function drawAxis() {
    ctx.clearRect(0, 0, 200, 200)
    const q = camera.quaternion.clone().invert()
    const axes = [
      { p: new T.Vector3(1, 0, 0), label: 'X', color: '#da5961' },
      { p: new T.Vector3(0, 1, 0), label: 'Y', color: '#259c78' },
      { p: new T.Vector3(0, 0, 1), label: 'Z', color: '#406bf3' },
    ]
    for (const a of axes) a.p.applyQuaternion(q)
    axes.sort((a, b) => a.p.z - b.p.z)
    ctx.lineWidth = 3
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.font = 'bold 21px sans-serif'
    for (const { p, color, label } of axes) {
      const x = 100 + 69 * p.x,
        y = 100 - 69 * p.y
      ctx.beginPath()
      ctx.moveTo(100, 100)
      ctx.lineTo(x, y)
      ctx.strokeStyle = color
      ctx.stroke()
      ctx.beginPath()
      ctx.arc(x, y, 17, 0, Math.PI * 2)
      ctx.fillStyle = color
      ctx.fill()
      ctx.fillStyle = '#fff'
      ctx.fillText(label, x, y + 1)
    }
  }

  const overlay = document.querySelector<HTMLCanvasElement>('#bones')!
  const ink = overlay.getContext('2d')!
  let rig: CharacterRig | undefined,
    selected = 0,
    visible = true,
    playing = false,
    clip = ''
  let edit: ((index: number, p: T.Vector3, commit: boolean) => void) | undefined
  let drag: { index: number; z: number; id: number } | undefined
  const markers: T.Vector3[] = []
  function drawBones() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight
    if (!w || !h) return
    ink.setTransform(overlay.width / w, 0, 0, overlay.height / h, 0, 0)
    ink.clearRect(0, 0, w, h)
    markers.length = 0
    if (!rig || !visible) return
    for (const [i, p] of rig.joints.entries()) {
      const world = clip
        ? rig.mesh.skeleton.bones[i].getWorldPosition(new T.Vector3())
        : stage.localToWorld(p.clone())
      const ndc = world.project(camera)
      markers.push(new T.Vector3(((1 + ndc.x) * w) / 2, ((1 - ndc.y) * h) / 2, ndc.z))
    }
    ink.lineCap = 'round'
    ink.beginPath()
    for (let i = 1; i < markers.length; i++) {
      const a = markers[parents[i]],
        b = markers[i]
      ink.moveTo(a.x, a.y)
      ink.lineTo(b.x, b.y)
    }
    ink.strokeStyle = '#16234fcc'
    ink.lineWidth = 6
    ink.stroke()
    ink.strokeStyle = '#7ae7fa'
    ink.lineWidth = 2.6
    ink.stroke()
    markers.forEach(({ x, y }, i) => {
      ink.beginPath()
      ink.arc(x, y, i === selected ? 8 : 5.5, 0, 2 * Math.PI)
      ink.fillStyle = i === selected ? '#375cf5' : '#162a50'
      ink.fill()
      ink.lineWidth = 2
      ink.strokeStyle = 'white'
      ink.stroke()
    })
  }
  function mouse(e: PointerEvent) {
    const rect = canvas.getBoundingClientRect()
    return new T.Vector2(e.clientX - rect.left, e.clientY - rect.top)
  }
  canvas.addEventListener(
    'pointerdown',
    (e) => {
      if (clip || !rig || !visible || drag || e.button !== 0) return
      const { x, y } = mouse(e)
      let index = -1,
        best = 15
      markers.forEach((p, i) => {
        const d = Math.hypot(p.x - x, p.y - y)
        if (d < best) {
          index = i
          best = d
        }
      })
      if (index < 0) return
      e.stopImmediatePropagation()
      canvas.setPointerCapture(e.pointerId)
      drag = { index, z: markers[index].z, id: e.pointerId }
      selected = index
      edit?.(index, rig.joints[index], false)
      draw()
    },
    true,
  )
  canvas.addEventListener('pointermove', (e) => {
    if (!drag || e.pointerId !== drag.id || !rig) return
    const { x, y } = mouse(e)
    const world = new T.Vector3(
      (x * 2) / canvas.clientWidth - 1,
      1 - (y * 2) / canvas.clientHeight,
      drag.z,
    ).unproject(camera)
    edit?.(drag.index, stage.worldToLocal(world), false)
    draw()
  })
  function endDrag(e: PointerEvent) {
    if (!drag || drag.id !== e.pointerId || !rig) return
    const i = drag.index
    drag = undefined
    edit?.(i, rig.joints[i], true)
  }
  canvas.addEventListener('lostpointercapture', endDrag)
  canvas.addEventListener('pointerup', endDrag, true)
  function draw() {
    renderer.render(scene, camera)
    drawAxis()
    drawBones()
  }
  controls.addEventListener('change', draw)
  const size = new T.Vector3(1, 1, 1)
  // Include the hip trajectory for high jumps. Frame once per clip so the
  // camera stays still through takeoff, landing and subsequent repeats.
  function jumpBounds(name: string) {
    const track = rig?.clips.find((c) => c.name === name)?.tracks.find((t) => t.name === 'Hips.position')
    if (!track || !rig) return
    const path = new T.Box3().setFromArray(track.values)
    const travel = path.getSize(new T.Vector3()).multiplyScalar(stage.scale.x)
    if (travel.y < 0.4 * size.y) return
    const center = path.getCenter(new T.Vector3()).sub(rig.joints[0]).multiplyScalar(stage.scale.x)
    return { center, travel }
  }
  function reset() {
    const jump = jumpBounds(clip)
    const extent = jump ? size.clone().add(jump.travel) : size
    const h = Math.max(extent.y, Math.max(extent.x, extent.z) / camera.aspect)
    const distance = (h * 0.78) / Math.tan((camera.fov * Math.PI) / 360) + size.z * 0.25
    controls.target.copy(jump?.center ?? new T.Vector3())
    camera.position
      .set(jump ? 1.7 : rig ? 0 : 1, rig ? 0 : 0.18, rig ? 1 : 0.54)
      .normalize()
      .multiplyScalar(distance)
      .add(controls.target)
    controls.update()
    draw()
  }
  const observer = new ResizeObserver(() => {
    if (!canvas.clientHeight) return
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.setSize(canvas.clientWidth, canvas.clientHeight, false)
    overlay.width = canvas.width
    overlay.height = canvas.height
    camera.aspect = canvas.clientWidth / canvas.clientHeight
    camera.updateProjectionMatrix()
    reset()
  })
  observer.observe(canvas)
  function replace(next: T.Mesh) {
    stage.remove(object)
    object = next
    object.material = materials[shading]
    stage.add(object)
    draw()
  }
  function loop() {
    let last = performance.now()
    renderer.setAnimationLoop(
      playing || controls.autoRotate
        ? (now) => {
            const dt = Math.min(0.1, Math.max(0, (now - last) / 1000))
            last = now
            if (playing) rig?.mixer.update(dt)
            if (controls.autoRotate && !drag) controls.update(dt)
            else draw()
          }
        : null,
    )
  }
  return {
    reset,
    setDark(dark: boolean) {
      floor.material.uniforms.dark.value = Number(dark)
      wire.color.setHex(dark ? 0x9db6ff : 0x364993)
      draw()
    },
    setModel({ geometry, material }: Asset, character?: CharacterRig) {
      rig = character
      drag = undefined
      selected = 0
      clip = ''
      playing = false
      loop()
      materials.paint = material
      geometry.computeBoundingBox()
      const bounds = geometry.boundingBox!
      const center = bounds.getCenter(new T.Vector3())
      bounds.getSize(size)
      const factor = 1.65 / Math.max(size.x, size.y, size.z)
      size.multiplyScalar(factor)
      stage.scale.setScalar(factor)
      stage.position.copy(center).multiplyScalar(-factor)
      floor.position.y = -size.y / 2 - 0.005
      floor.material.uniforms.footprint.value.set(Math.max(0.42, size.x), Math.max(0.42, size.z))
      replace(character?.mesh ?? new T.Mesh(geometry, material))
      reset()
    },
    onEdit(handler: NonNullable<typeof edit>) {
      edit = handler
    },
    rebind() {
      if (rig) replace(rig.mesh)
    },
    select(i: number) {
      selected = i
      draw()
    },
    bones(show: boolean) {
      visible = show
      draw()
    },
    motion(name: string, play: boolean) {
      if (clip !== name) {
        const reframe = jumpBounds(clip) || jumpBounds(name)
        clip = name
        rig?.pose(name)
        if (reframe) reset()
      }
      playing = !!name && play
      loop()
      draw()
    },
    mode(mode: Mode) {
      shading = mode
      object.material = materials[mode]
      draw()
    },
    grid(show: boolean) {
      floor.material.uniforms.grid.value = Number(show)
      draw()
    },
    spin(play: boolean) {
      controls.autoRotate = play
      loop()
    },
  }
}
