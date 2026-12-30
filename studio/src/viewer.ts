import * as T from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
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
  const materials = { paint: clay, clay, wire }
  const object = new T.Mesh<T.BufferGeometry, T.Material>(new T.BufferGeometry(), clay)
  scene.add(object)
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
      uniforms: { grid: { value: 1 }, footprint: { value: new T.Vector2(1, 1) } },
      transparent: true,
      depthWrite: false,
      vertexShader: `varying vec2 p;
    void main(){ p=position.xy; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
      fragmentShader: `varying vec2 p; uniform float grid; uniform vec2 footprint;
    void main(){
      vec2 q=p*5.;
      vec2 l=abs(fract(q-.5)-.5)/max(fwidth(q),vec2(.00001));
      float line=1.-min(min(l.x,l.y),1.);
      float fade=1.-smoothstep(1.,5.,length(p));
      float d=length(p/footprint);
      float shade=.16*exp(-3.*d*d)+.14*exp(-12.*d*d);
      gl_FragColor=vec4(.12,.19,.32,shade+line*fade*.11*grid);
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

  function draw() {
    renderer.render(scene, camera)
    drawAxis()
  }
  controls.addEventListener('change', draw)
  const size = new T.Vector3(1, 1, 1)
  function reset() {
    const h = Math.max(size.y, Math.max(size.x, size.z) / camera.aspect)
    const distance = (h * 0.78) / Math.tan((Math.PI * camera.fov) / 360) + size.z * 0.25
    controls.target.set(0, 0, 0)
    camera.position.set(1, 0.18, 0.54).normalize().multiplyScalar(distance)
    controls.update()
    draw()
  }
  const observer = new ResizeObserver(() => {
    if (!canvas.clientHeight) return
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.setSize(canvas.clientWidth, canvas.clientHeight, false)
    camera.aspect = canvas.clientWidth / canvas.clientHeight
    camera.updateProjectionMatrix()
    reset()
  })
  observer.observe(canvas)
  return {
    reset,
    setModel({ geometry, material }: Asset) {
      materials.paint = material
      object.material = material
      geometry.computeBoundingBox()
      const bounds = geometry.boundingBox!
      const center = bounds.getCenter(new T.Vector3())
      bounds.getSize(size)
      const factor = 1.65 / Math.max(size.x, size.y, size.z)
      size.multiplyScalar(factor)
      object.geometry = geometry
      object.scale.setScalar(factor)
      object.position.copy(center).multiplyScalar(-factor)
      floor.position.y = -size.y / 2 - 0.005
      floor.material.uniforms.footprint.value.set(Math.max(0.42, size.x), Math.max(0.42, size.z))
      reset()
    },
    mode(mode: Mode) {
      object.material = materials[mode]
      draw()
    },
    grid(show: boolean) {
      floor.material.uniforms.grid.value = Number(show)
      draw()
    },
    spin(play: boolean) {
      controls.autoRotate = play
      let last = performance.now()
      renderer.setAnimationLoop(
        play
          ? (now: number) => {
              controls.update(Math.min((now - last) / 1000, 0.05))
              last = now
            }
          : null,
      )
    },
  }
}
