// Draws the placeholder app icon: a curling wave in the style of the 🌊
// emoji (original artwork; App Review rejects icons that reuse Apple's emoji
// images). Usage: swift scripts/make_icon.swift App/Assets.xcassets/AppIcon.appiconset/AppIcon.png
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

let size = 1024
let out = URL(fileURLWithPath: CommandLine.arguments.dropFirst().first ?? "AppIcon.png")

func rgb(_ hex: UInt32, _ alpha: CGFloat = 1) -> CGColor {
    CGColor(
        srgbRed: CGFloat((hex >> 16) & 0xFF) / 255, green: CGFloat((hex >> 8) & 0xFF) / 255,
        blue: CGFloat(hex & 0xFF) / 255, alpha: alpha)
}

// Opaque RGB (App Store icons must not have an alpha channel).
let ctx = CGContext(
    data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: 0,
    space: CGColorSpace(name: CGColorSpace.sRGB)!,
    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
// Draw in y-down coordinates.
ctx.translateBy(x: 0, y: CGFloat(size))
ctx.scaleBy(x: 1, y: -1)

func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: x, y: y) }

func linearFill(_ path: CGPath, _ colors: [CGColor], from: CGPoint, to: CGPoint) {
    ctx.saveGState()
    ctx.addPath(path)
    ctx.clip()
    let gradient = CGGradient(
        colorsSpace: CGColorSpace(name: CGColorSpace.sRGB), colors: colors as CFArray, locations: nil)!
    ctx.drawLinearGradient(gradient, start: from, end: to, options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
    ctx.restoreGState()
}

func fill(_ path: CGPath, _ color: CGColor) {
    ctx.addPath(path)
    ctx.setFillColor(color)
    ctx.fillPath()
}

func stroke(_ path: CGPath, _ color: CGColor, width: CGFloat) {
    ctx.addPath(path)
    ctx.setStrokeColor(color)
    ctx.setLineWidth(width)
    ctx.setLineCap(.round)
    ctx.setLineJoin(.round)
    ctx.strokePath()
}

func circle(_ c: CGPoint, _ r: CGFloat, _ color: CGColor) {
    fill(CGPath(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r), transform: nil), color)
}

// Sky.
linearFill(
    CGPath(rect: CGRect(x: 0, y: 0, width: size, height: size), transform: nil),
    [rgb(0xF4FAFF), rgb(0xCBE6FA)], from: p(0, 0), to: p(0, 1024))

// The curl: a logarithmic spiral that starts at the crest (upper right),
// rolls over the top to the left, down, and back in on itself.
let center = p(430, 400)
let theta0 = -50.0 * .pi / 180  // y-down: negative angles point up
let turns = 1.3
let r0: CGFloat = 255, rEnd: CGFloat = 34
let k = log(r0 / rEnd) / CGFloat(turns * 2 * .pi)
func spiralPoint(_ t: CGFloat, offset: CGFloat) -> CGPoint {
    // t from 0 (crest) to 1 (centre of the curl)
    let theta = CGFloat(theta0) - t * CGFloat(turns * 2 * .pi)
    let r = r0 * exp(-k * t * CGFloat(turns * 2 * .pi)) + offset
    return p(center.x + r * cos(theta), center.y + r * sin(theta))
}
func tubeWidth(_ t: CGFloat) -> CGFloat {
    let r = r0 * exp(-k * t * CGFloat(turns * 2 * .pi))
    return 0.62 * r
}
let steps = 240

// Wave body: the back rises from the right to the crest; the face drops
// from under the curl to the left.
let crest = spiralPoint(0, offset: 0)
let crestInner = spiralPoint(0, offset: -tubeWidth(0) / 2)  // where the barrel meets the back
let faceTop = p(520, 545)  // where the face meets the bottom of the curl
let body = CGMutablePath()
body.move(to: p(1024, 1024))
body.addLine(to: p(1024, 560))
body.addCurve(to: spiralPoint(0, offset: tubeWidth(0) / 2), control1: p(1000, 330), control2: p(800, 150))
body.addLine(to: spiralPoint(0.04, offset: 0))  // tuck under the tube: no seam
body.addLine(to: crestInner)
body.addCurve(to: faceTop, control1: p(660, 330), control2: p(620, 500))
body.addCurve(to: p(0, 905), control1: p(450, 760), control2: p(220, 890))
body.addLine(to: p(0, 1024))
body.closeSubpath()
linearFill(body, [rgb(0x0F3F8C), rgb(0x1F67C4), rgb(0x2F86E0)], from: p(700, 160), to: p(400, 1000))

// Lighter bands along the back of the wave.
for (i, alpha) in [(0, 0.5), (1, 0.36), (2, 0.24)] {
    let d = CGFloat(i) * 92
    let band = CGMutablePath()
    band.move(to: p(990 - d * 0.15, 650 + d * 0.9))
    band.addCurve(
        to: p(700 - d * 0.35, 300 + d * 1.1), control1: p(960 - d * 0.25, 470 + d), control2: p(850 - d * 0.3, 330 + d))
    stroke(band, rgb(0x5FAAF0, alpha), width: 24)
}

// Hollow of the curl: lighter water inside the first turn.
let hollow = CGMutablePath()
hollow.move(to: crestInner)
for i in 0...steps {  // starts just inside the tube so no edge shows at its end
    hollow.addLine(to: spiralPoint(0.03 + 0.44 * CGFloat(i) / CGFloat(steps), offset: 0))
}
hollow.addCurve(to: faceTop, control1: p(470, 520), control2: p(500, 545))
hollow.addCurve(to: crestInner, control1: p(620, 500), control2: p(660, 330))
hollow.closeSubpath()
linearFill(hollow, [rgb(0xC4E6FC), rgb(0x5DA9EC)], from: p(360, 280), to: p(600, 540))

// The tube itself, tapering as it rolls in.
let tube = CGMutablePath()
tube.move(to: spiralPoint(0, offset: tubeWidth(0) / 2))
for i in 1...steps {
    let t = CGFloat(i) / CGFloat(steps)
    tube.addLine(to: spiralPoint(t, offset: tubeWidth(t) / 2))
}
for i in stride(from: steps, through: 0, by: -1) {
    let t = CGFloat(i) / CGFloat(steps)
    tube.addLine(to: spiralPoint(t, offset: -tubeWidth(t) / 2))
}
tube.closeSubpath()
linearFill(tube, [rgb(0x0E3C88), rgb(0x1B5FBD), rgb(0x2C7FDB)], from: p(430, 130), to: p(430, 560))

// Inner highlight running along the tube.
let highlight = CGMutablePath()
highlight.move(to: spiralPoint(0.04, offset: -tubeWidth(0.04) * 0.12))
for i in 1...steps {
    let t = 0.04 + 0.6 * CGFloat(i) / CGFloat(steps)
    highlight.addLine(to: spiralPoint(t, offset: -tubeWidth(t) * 0.12))
}
stroke(highlight, rgb(0x6DB5F2, 0.55), width: 12)

// Foam riding the outer edge of the curl, from the crest over to the lip,
// breaking into "claws" and spray.
for i in 0...22 {
    let t = 0.01 + 0.40 * CGFloat(i) / 22
    let w = tubeWidth(t)
    let c = spiralPoint(t, offset: w / 2 - w * 0.05)
    circle(c, w * 0.30 + 6, rgb(0xFFFFFF))
}
let lip = spiralPoint(0.43, offset: tubeWidth(0.43) / 2)
for (dx, dy, r) in [(-10.0, 18.0, 26.0), (25, 40, 20), (-38, 52, 17), (2, 78, 13), (-48, 95, 10), (-12, 122, 8), (-60, 140, 6)]
    as [(CGFloat, CGFloat, CGFloat)]
{
    circle(p(lip.x + dx, lip.y + dy), r, rgb(0xFFFFFF))
}

// Foreground swell with a foam edge.
let swell = CGMutablePath()
swell.move(to: p(0, 845))
swell.addCurve(to: p(520, 850), control1: p(170, 790), control2: p(350, 905))
swell.addCurve(to: p(1024, 800), control1: p(700, 795), control2: p(860, 870))
swell.addLine(to: p(1024, 1024))
swell.addLine(to: p(0, 1024))
swell.closeSubpath()
linearFill(swell, [rgb(0x3A95EA), rgb(0x2373CF)], from: p(0, 800), to: p(0, 1024))
let swellEdge = CGMutablePath()
swellEdge.move(to: p(0, 845))
swellEdge.addCurve(to: p(520, 850), control1: p(170, 790), control2: p(350, 905))
swellEdge.addCurve(to: p(1024, 800), control1: p(700, 795), control2: p(860, 870))
stroke(swellEdge, rgb(0xFFFFFF), width: 22)

let image = ctx.makeImage()!
let dest = CGImageDestinationCreateWithURL(out as CFURL, UTType.png.identifier as CFString, 1, nil)!
CGImageDestinationAddImage(dest, image, nil)
guard CGImageDestinationFinalize(dest) else { fatalError("could not write \(out.path)") }
print("wrote \(out.path)")
