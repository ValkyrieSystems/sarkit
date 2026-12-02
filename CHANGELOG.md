# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- CGD pixel coordinate transformations in `sarkit.sidd`


## [1.12.1] - 2026-11-17

### Added
- Extended `jbpy` version compatibility

### Fixed
- Improved estimation of expected values in `sarkit.verification.SicdConsistency.check_deltakpoly`


## [1.12.0] - 2026-09-17

### Added
- Support for SICD v1.0 (XML namespace: `urn:SICD:1.0.1`) and SICD v1.2
- `check_uniform_wgtfunct` and `check_wgtfunct_half_power_width` to `sarkit.verification.SicdConsistency`

### Fixed
- Relaxed tolerance in `sarkit.verification.SicdConsistency.check_uniform_ipr_width`


## [1.11.0] - 2026-09-01

### Added
- `compute_dwelltimes_using_poly` to `sarkit.cphd`
- `get_channel_image_area`, `get_extended_image_area`, and `get_scene_image_area` to `sarkit.cphd` and `sarkit.crsd`
- XML-only SignalNormal check to `sarkit.verification.CphdConsistency.check_channel_signalnormal`
- GeoInfo/Polygon winding check for SICD

### Removed
- Unused `_processing` module

### Fixed
- `dtype_to_pvp_element`/`dtype_to_ppp_element`failures due to dtype endianness in `sarkit.cphd` and `sarkit.crsd`
- Erroneous transpose in sensitivity matrix outputs of `sarkit.sicd.projection.compute_gp_xy_parameters`
- Ignore non-elements in XmlHelper, ElementWrapper, and transcoders
- Calculation of COA times for bistatic images in `sarkit.sicd.projection.compute_coa_pos_vel`
- GeoInfo/Polygon winding checks for CRSD and CPHD


## [1.10.1] - 2026-07-31

### Fixed
- Warnings logged when not all CRSD support arrays written
- Allow NaN in TxACX, TxACY, TxEB PVPs to indicate no transmit pulse for the vector


## [1.10.0] - 2026-06-25

### Added
- PVP convenience functions `dtype_to_pvp_element` and `get_defined_pvp_dtype` in `sarkit.cphd`
- PVP convenience functions `dtype_to_pvp_element` and `get_defined_pvp_dtype` in `sarkit.crsd`
- PPP convenience functions `dtype_to_ppp_element` and `get_defined_ppp_dtype` in `sarkit.crsd`

### Fixed
- Dimensionality mismatch in `sarkit.sicd.projection.apply_apos` for non-scalar projection sets
- Object construction via `sarkit.sicd.projection.AdjustableParameterOffsets.from_xml` when XML contains zeroes
- Use most recent CRSD v1.0 XML schema (dated 2026-05-15)


## [1.9.0] - 2026-06-10

### Added
- Antenna parameters computations `compute_eb` and `compute_apat` in `sarkit.crsd`

### Changed
- Minimum supported version of Python raised to 3.12

### Fixed
- Erroneous output dimensionality for scalar inputs to `sarkit.crsd.interpolate_support_array`


## [1.8.1] - 2026-06-03

### Fixed
- Failure when writing very small SICDs
- `ElementWrapper.setdefault` now properly inserts subelements
- References to TxId and ChId in _cphd_consistency


## [1.8.0] - 2026-05-06

### Added
- Additional SICD consistency checks for v1.4.0+ conditional fields and v1.5-introduced polygons
- Conversions between {row, col}, {irow, icol}, and {xrow, ycol} SICD coordinate systems


## [1.7.1] - 2026-04-27

### Fixed
- Calculation of SCPCOA/Bistatic/RcvPlatform/DopplerConeAng in `sarkit.sicd.compute_scp_coa`


## [1.7.0] - 2026-04-20

### Added
- Support for SICD v1.5 including bistatic DEM projection and expanded projection sensitivity and error propagation
  functionality in `sarkit.sicd.projection`
- Additional CPHD consistency checks for optional antenna & polarization fields introduced in v1.1.0
- `--txsequences` argument to `crsdinfo` for listing transmit pulse sequences
- Methods for converting to & from image area coordinates in `sarkit.crsd`

### Fixed
- Frame enumerations in `sarkit.sicd.projection.compute_ecef_pv_transformation`


## [1.6.0] - 2026-03-30

### Added
- `ElementWrapper.findall` and `ElementWrapper.find` methods
- Additional CPHD consistency checks for Support Arrays and associated unit tests
- Methods for converting to & from image area coordinates in `sarkit.cphd`
- Methods for computing "reference times" in `sarkit.cphd`


## [1.5.0] - 2026-03-04

### Added
- Additional CRSD checks and associated unit tests
- Read methods now support an optional "out" argument


## [1.4.1] - 2026-02-06

### Added
- Extended `jbpy` version compatibility


## [1.4.0] - 2026-01-26

### Added
- Option to use SIDD v1.0/2.0 image angle convention in `sarkit.sidd.compute_angles`
- Support for Python 3.14
- `sarkit.wgs84.GM` constant
- Additional error checking in Transcoders and ElementWrappers

### Changed
- `jbpy` dependency updated

### Fixed
- SIDD v2.0 ANG_MAG types properly transcode to `AngleMagnitudeType`
- SICDConsistency.check_image_corners and SIDDConsistency.check_geodata_image_corners made more robust


## [1.3.0] - 2025-11-11

### Added
- Ability to read and write SIDD legend segments
- Additional CPHD consistency checks and associated unit tests
- SIDD Coordinate Transforms for GGD, CGD, and PFGD coordinate systems

### Changed
- `jbpy` dependency updated
- `verification` packaging extra functionality and dependencies moved to the base package

### Fixed
- SICD consistency failure when optional ValidData polygon was omitted
- Handling of CPHD and CRSD with padded PVP/PPP sets


## [1.2.0] - 2025-10-13

### Added
- Ability to read and write SIDD DED segments
- SICD and SIDD consistency checks for ValidData bounds
- Support for SIDD v1.0

### Changed
- Improved read performance
- Pinned `jbpy` dependency

### Fixed
- SICD consistency failure when optional IPP Sets were omitted
- `ElementWrapper` not creating non-repeatable subelement for empty dict


## [1.1.0] - 2025-09-29

### Added
- `sarkit.cphd.Reader` support for reading a subset of vectors
- New `check_*`methods for SICD consistency
- More complete unit tests for SICD consistency
- `ElementWrapper.get` now supports the `default` parameter

### Changed
- `ElementWrapper.__contains__` now raises `KeyError` for impossible keys

### Fixed
- Minor bugfixes for existing SICD consistency `check_*` methods


## [1.0.1] - 2025-09-09

### Fixed
- Use most recent SICD v1.4.0 XML schema (dated 2024-05-01)


## [1.0.0] - 2025-09-04

### Added
- CPHD reference geometry calculations
- CRSD reference geometry and related computations

### Changed
- CLIs renamed from `<>-consistency` to `<>check`
- Rearranged CRSD reference geometry API
- Rearranged SICD sensitivity/error propagation API

### Removed
- Several incomplete / NotImplemented APIs


## [0.12.0] - 2025-08-18

### Added
- Support for reading a sub-image from a SICD NITF

### Fixed
- Handling of non-UTC datetime fields in SICD and SIDD


## [0.11.0] - 2025-08-11

### Added
- Support for writing masked arrays in CRSD
- CLI utilities now use `smart_open` if it is installed
- Added `crsdinfo` CLI utility
- Added `cphdinfo` CLI utility
- Added `sicdinfo` CLI utility
- Added `siddinfo` CLI utility

### Changed
- Simplified some CPHD consistency checks


## [0.10.0] - 2025-07-16

### Added
- ElementWrapper classes for interacting with SAR XML
- Improved handling of Compressed CRSD
- Support for using `smart_open` to open remote files

### Fixed
- SICD consistency checker's SegmentList checks


## [0.9.0] - 2025-07-01

### Changed
- Replaced built in NITF parsing with `jbpy`


## [0.8.0] - 2025-06-18

### Added
- CRSD v1.0 Reading and Writing
- SICD RIC frame handling

### Removed
- Support for CRSD v1.0 DRAFT


## [0.7.0] - 2025-05-26

### Added
- SIDD geometry calculations
- SIDD consistency checker


## [0.6.1] - 2025-05-07

### Added
- Support for python 3.13
- SICD segmentation check to consistency checker

### Fixed
- Writing CPHDs without support arrays
- SICD projection to a DEM surface not iterating enough


## [0.6.0] - 2025-04-16

### Added
- Support for `numpy` >= 1.25
- SICD projeciton to a DEM surface
- SICD sensitivity matricies calculations

### Changed
- Improved consistency checker APIs


## [0.5.0] - 2025-04-02

### Changed
- Improved SICD projection API


## [0.4.0] - 2025-03-25

### Added
- Support for SIDD MONO8LU and RGB8LU pixel types
- Partial support for compressed CRSD

### Changed
- Even flatter API structure


## [0.3.0] - 2025-03-13

### Changed
- Further API refinements


## [0.2.0] - 2025-02-20

### Added
- Support for APOs in SICD projections
- Better handling of SIDD MONO16I and RGB24I pixel types

### Changed
- Reworked API to have flatter structure


## [0.1.0] - 2025-01-22

### Added
- Limited CRSD DRAFT Reading and Writing
- Limited CPHD Reading and Writing
- Limited SICD Reading and Writing
- Limited SIDD NITF Reading and Writing

[unreleased]: https://github.com/ValkyrieSystems/sarkit/compare/v1.12.1...HEAD
[1.12.1]: https://github.com/ValkyrieSystems/sarkit/compare/v1.12.0...v1.12.1
[1.12.0]: https://github.com/ValkyrieSystems/sarkit/compare/v1.11.0...v1.12.0
[1.11.0]: https://github.com/ValkyrieSystems/sarkit/compare/v1.10.1...v1.11.0
[1.10.1]: https://github.com/ValkyrieSystems/sarkit/compare/v1.10.0...v1.10.1
[1.10.0]: https://github.com/ValkyrieSystems/sarkit/compare/v1.9.0...v1.10.0
[1.9.0]: https://github.com/ValkyrieSystems/sarkit/compare/v1.8.1...v1.9.0
[1.8.1]: https://github.com/ValkyrieSystems/sarkit/compare/v1.8.0...v1.8.1
[1.8.0]: https://github.com/ValkyrieSystems/sarkit/compare/v1.7.1...v1.8.0
[1.7.1]: https://github.com/ValkyrieSystems/sarkit/compare/v1.7.0...v1.7.1
[1.7.0]: https://github.com/ValkyrieSystems/sarkit/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/ValkyrieSystems/sarkit/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/ValkyrieSystems/sarkit/compare/v1.4.1...v1.5.0
[1.4.1]: https://github.com/ValkyrieSystems/sarkit/compare/v1.4.0...v1.4.1
[1.4.0]: https://github.com/ValkyrieSystems/sarkit/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/ValkyrieSystems/sarkit/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/ValkyrieSystems/sarkit/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/ValkyrieSystems/sarkit/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/ValkyrieSystems/sarkit/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/ValkyrieSystems/sarkit/compare/v0.12.0...v1.0.0
[0.12.0]: https://github.com/ValkyrieSystems/sarkit/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/ValkyrieSystems/sarkit/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/ValkyrieSystems/sarkit/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/ValkyrieSystems/sarkit/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/ValkyrieSystems/sarkit/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/ValkyrieSystems/sarkit/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/ValkyrieSystems/sarkit/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/ValkyrieSystems/sarkit/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/ValkyrieSystems/sarkit/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/ValkyrieSystems/sarkit/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/ValkyrieSystems/sarkit/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ValkyrieSystems/sarkit/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/ValkyrieSystems/sarkit/releases/tag/v0.1.0
