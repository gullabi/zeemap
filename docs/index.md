# zeemap

**Map the magnetic fields of white dwarfs from their spectra, and find out how sure you can be.**

zeemap fits a magnetic field geometry (an offset dipole with quadrupole and octupole, or a centred expansion in
spherical harmonics up to l = 4) to phase-resolved Stokes I and V/I spectra of a magnetic white dwarf. It does no
radiative transfer itself: it reads a library of precomputed local spectra on a grid of temperature, field strength
and field angle, made by a magnetic model-atmosphere code such as [OpenWD](https://github.com/kareemelbadry/OpenWD).

![A toy star's intensity and circular polarisation spectra with the best zeemap model on top, and the fitted
dipole's field strength over the visible disc.](images/quickstart_fit.png)

Quite different fields can explain the same spectra, so zeemap does not stop at one best geometry:

- **It searches widely.** Many starting points; the good solutions are grouped into *families*, solutions you can
  move between without the fit getting much worse. You see each distinct answer.
- **It says how well each quantity is constrained.** Profiles per family, MCMC error bars inside each solution, a
  noise model fitted to each star, and systematic shifts (another temperature, another library) reported next to the
  error bars, never added into them.
- **It is reproducible and tested.** Every fit records its configuration, versions, seed and input checksums; more
  than 450 checks run on every change.

## Get started

The [README on GitHub](https://github.com/gullabi/zeemap#quick-start-about-10-minutes-no-data-needed) has a quick start
that needs no data: it makes a toy library and a fake star, and fits it on a laptop.

## Read more

| if you want to ... | read |
|---|---|
| prepare your library and observations | [Formats](FORMATS.md) |
| look up a term (family, mode, profile, ...) | [Glossary](GLOSSARY.md) |
| know what zeemap promises, requirement by requirement | [Specification](SPEC.md) |
| understand how it works inside | [Design](DESIGN.md) |
| know how it is tested | [Verification](VERIFICATION.md) |
| know why it was built this way | [Decisions](DECISIONS.md) |

zeemap is alpha software (version 0.1), BSD-3-Clause licensed, at
[github.com/gullabi/zeemap](https://github.com/gullabi/zeemap). Questions and bug reports: GitHub issues.
