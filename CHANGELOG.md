# Changelog

## [4.14.1](https://github.com/andymai/brepkit/compare/v4.14.0...v4.14.1) (2027-01-02)


### Bug Fixes

* **algo,operations:** read a spline wall closed to a tip at both ends ([#3210](https://github.com/andymai/brepkit/issues/3210)) ([633fdca](https://github.com/andymai/brepkit/commit/633fdca861d376efee4fc692473be198c629ed4a))
* **algo,operations:** round a rim over a lug on its wall ([#3207](https://github.com/andymai/brepkit/issues/3207)) ([3cf5807](https://github.com/andymai/brepkit/commit/3cf5807402a9db7210a6e48a93c7594ca725a9f4))
* **algo:** read spline sides on their curves, not their chords ([#3213](https://github.com/andymai/brepkit/issues/3213)) ([4a13621](https://github.com/andymai/brepkit/commit/4a13621bd70badf5690e14597682d8e8772ee3e8))
* **blend:** rest the second round of a tapering strip on the first ([#3206](https://github.com/andymai/brepkit/issues/3206)) ([ee06ba5](https://github.com/andymai/brepkit/commit/ee06ba5ec44e195f3d7fd59dcc9441adfb56043a))
* **check:** integrate a cone face exactly through its apex ([#3214](https://github.com/andymai/brepkit/issues/3214)) ([b9dd45b](https://github.com/andymai/brepkit/commit/b9dd45bab7e4b8d7d31f90597a4a2ad9ed18cb2a))
* **math:** keep the nearest-point search off a loop's far side ([#3222](https://github.com/andymai/brepkit/issues/3222)) ([44447e8](https://github.com/andymai/brepkit/commit/44447e895dc520b91745f461fedf39fb5b03fd48))
* **operations:** run a round on past a step narrower than it ([#3203](https://github.com/andymai/brepkit/issues/3203)) ([0497d3f](https://github.com/andymai/brepkit/commit/0497d3f45ecfa439f1f4b84bed32b15c4331509d))
* **wasm:** give a point on a plane its own u and v in any direction ([#3215](https://github.com/andymai/brepkit/issues/3215)) ([4061dc9](https://github.com/andymai/brepkit/commit/4061dc94a23657a66ee9251c176d5e3582cdcaf7))

## [4.14.0](https://github.com/andymai/brepkit/compare/v4.13.10...v4.14.0) (2027-01-02)


### Features

* **fillet:** round edges past corners tighter than the radius ([#3200](https://github.com/andymai/brepkit/issues/3200)) ([8a45de1](https://github.com/andymai/brepkit/commit/8a45de1b6ff400c5395f049290cdc93fb450a006))


### Bug Fixes

* **algo:** link a section that starts inside a split rim ([#3216](https://github.com/andymai/brepkit/issues/3216)) ([24fe18c](https://github.com/andymai/brepkit/commit/24fe18c1d6d6f2305a56fef5ed953b0759d71ae9))

## [4.13.10](https://github.com/andymai/brepkit/compare/v4.13.9...v4.13.10) (2027-01-02)


### Bug Fixes

* **blend:** join rounds at a corner where one's contact is straight ([#3197](https://github.com/andymai/brepkit/issues/3197)) ([33596ab](https://github.com/andymai/brepkit/commit/33596abb4cc04224febbb9cd0e5661d768ba2944))
* **blend:** read a narrow face's straight spline ends as straight ([#3204](https://github.com/andymai/brepkit/issues/3204)) ([2f2dce4](https://github.com/andymai/brepkit/commit/2f2dce48beb9505ebc9113509bc2cc380df2667b))

## [4.13.9](https://github.com/andymai/brepkit/compare/v4.13.8...v4.13.9) (2027-01-02)


### Bug Fixes

* **algo:** cut a flush hole whose outline is one closed B-spline ([#3209](https://github.com/andymai/brepkit/issues/3209)) ([a8548cb](https://github.com/andymai/brepkit/commit/a8548cba30fec0d0d74baa9b7e7da15919243fd1))

## [4.13.8](https://github.com/andymai/brepkit/compare/v4.13.7...v4.13.8) (2027-01-02)


### Bug Fixes

* **algo:** keep the seam of a dome whose rim is several edges ([#3205](https://github.com/andymai/brepkit/issues/3205)) ([db6ab95](https://github.com/andymai/brepkit/commit/db6ab951000ea7cddfd20c701f276691263b4df2))
* **heal:** add no seam to a cone slice with its corner at the apex ([#3208](https://github.com/andymai/brepkit/issues/3208)) ([7114fcf](https://github.com/andymai/brepkit/commit/7114fcfef4b1ae51fd038a33acbd7de880c28db4))
* **heal:** join coplanar faces when one is stored facing away ([#3199](https://github.com/andymai/brepkit/issues/3199)) ([16c7ced](https://github.com/andymai/brepkit/commit/16c7cedce899075eef279306b986aafd9b656864))

## [4.13.7](https://github.com/andymai/brepkit/compare/v4.13.6...v4.13.7) (2027-01-01)


### Bug Fixes

* **blend:** cut a closed edge exactly where a contact splits it ([#3190](https://github.com/andymai/brepkit/issues/3190)) ([8907997](https://github.com/andymai/brepkit/commit/89079977e5d5f0fc5dbe7c179ddd5e21ef535014))
* **math:** cast rays at a surface whose knots are not clamped patch by patch ([#3192](https://github.com/andymai/brepkit/issues/3192)) ([e9ec1f7](https://github.com/andymai/brepkit/commit/e9ec1f7331e1002be6ac6414da55a2caf376be57))
* **operations:** roll a hollow edge's round over a lower wall on to the next face ([#3193](https://github.com/andymai/brepkit/issues/3193)) ([c44939c](https://github.com/andymai/brepkit/commit/c44939c61bd6dd96cc89199b25d6011637bfaf07))

## [4.13.6](https://github.com/andymai/brepkit/compare/v4.13.5...v4.13.6) (2027-01-01)


### Bug Fixes

* **blend:** round a straight edge whose corner is stored off its faces ([#3181](https://github.com/andymai/brepkit/issues/3181)) ([070b00f](https://github.com/andymai/brepkit/commit/070b00f0e89c922e0f2fee84edd17320faebef44))
* **blend:** round two splines that turn by a hair at their join ([#3183](https://github.com/andymai/brepkit/issues/3183)) ([7711d83](https://github.com/andymai/brepkit/commit/7711d8371f9067474012a9a32c06ee70eec5b494))
* **math:** run a section on along a patch side to where it leaves ([#3176](https://github.com/andymai/brepkit/issues/3176)) ([f204f9f](https://github.com/andymai/brepkit/commit/f204f9f075b400b29b7854f6eb25a954eaf5311d))

## [4.13.5](https://github.com/andymai/brepkit/compare/v4.13.4...v4.13.5) (2027-01-01)


### Bug Fixes

* **blend:** round a freeform hole's rim across its wall's seam ([#3182](https://github.com/andymai/brepkit/issues/3182)) ([8e5c765](https://github.com/andymai/brepkit/commit/8e5c765c071488945a0134f56b16088252b34752))

## [4.13.4](https://github.com/andymai/brepkit/compare/v4.13.3...v4.13.4) (2027-01-01)


### Bug Fixes

* **blend:** a round that runs off a thin face was built wrong ([#3186](https://github.com/andymai/brepkit/issues/3186)) ([a4f6719](https://github.com/andymai/brepkit/commit/a4f6719962b83ccc9ee4d607f0e85f55603e8fad))
* **blend:** do not repeat the last section past a round's end ([#3180](https://github.com/andymai/brepkit/issues/3180)) ([d62bb2b](https://github.com/andymai/brepkit/commit/d62bb2b73d9bbf5d56bf0a22adc0cb5cacbf7f06))
* **blend:** join two rounds at a corner far from a hole ([#3184](https://github.com/andymai/brepkit/issues/3184)) ([8124678](https://github.com/andymai/brepkit/commit/8124678b5b67c7f310fb8cf39e58051dd4c7b530))

## [4.13.3](https://github.com/andymai/brepkit/compare/v4.13.2...v4.13.3) (2027-01-01)


### Bug Fixes

* **algo:** keep every short stretch of a section, ended on its corners ([#3172](https://github.com/andymai/brepkit/issues/3172)) ([a7d6860](https://github.com/andymai/brepkit/commit/a7d68601b3e703b75473839c4cb25def23470d72))
* **blend:** round two edges meeting at a leaning wall ([#3179](https://github.com/andymai/brepkit/issues/3179)) ([edc2c4f](https://github.com/andymai/brepkit/commit/edc2c4f946cb01aaf21f18a75c08aff2fef19c63))

## [4.13.2](https://github.com/andymai/brepkit/compare/v4.13.1...v4.13.2) (2027-01-01)


### Bug Fixes

* **algo:** keep a cut along the diameter of a two-arc rim ([#3177](https://github.com/andymai/brepkit/issues/3177)) ([fe62b5c](https://github.com/andymai/brepkit/commit/fe62b5c449e56a09b7c0b5dce56f41c877a9ab01))
* **blend:** keep the round of a narrow ledge a cylinder ([#3175](https://github.com/andymai/brepkit/issues/3175)) ([fe3ae6a](https://github.com/andymai/brepkit/commit/fe3ae6a7a2be1fcbc0b4c04dd0ebc68bf2479f4b))
* **blend:** let rounds meet on a seam another round ends at ([#3174](https://github.com/andymai/brepkit/issues/3174)) ([cb6a70c](https://github.com/andymai/brepkit/commit/cb6a70c07f6c868bf6e24af567534fda8888184c))

## [4.13.1](https://github.com/andymai/brepkit/compare/v4.13.0...v4.13.1) (2026-12-31)


### Bug Fixes

* **check:** read points beside a rim against its real edges ([#3168](https://github.com/andymai/brepkit/issues/3168)) ([a1d039c](https://github.com/andymai/brepkit/commit/a1d039c60e3aeee87e4852c40b33e8a89d9ac1b5))

## [4.13.0](https://github.com/andymai/brepkit/compare/v4.12.27...v4.13.0) (2026-12-31)


### Features

* **operations:** round an edge a recess's or hole's mouth reaches under ([#3136](https://github.com/andymai/brepkit/issues/3136)) ([b17224c](https://github.com/andymai/brepkit/commit/b17224c220ec83e64dbc1f64be8bd1279f4519e0))


### Bug Fixes

* **blend:** run a leg on to the round under its foot ([#3151](https://github.com/andymai/brepkit/issues/3151)) ([831c0fd](https://github.com/andymai/brepkit/commit/831c0fd6ed52f2928a30d19df3d7556aedd6f3be))

## [4.12.27](https://github.com/andymai/brepkit/compare/v4.12.26...v4.12.27) (2026-12-31)


### Bug Fixes

* **algo:** keep a long spline edge's pcurve beside it ([#3154](https://github.com/andymai/brepkit/issues/3154)) ([24f2dca](https://github.com/andymai/brepkit/commit/24f2dca347c439f0e9b604845f35b76c287ec0d7))
* **blend:** end a cone wall's round on a flat wall beside it ([#3159](https://github.com/andymai/brepkit/issues/3159)) ([f290671](https://github.com/andymai/brepkit/commit/f290671e9b4675ab3e28e363c1f1317db0dda86d))
* **blend:** end a walked round past its cap's corner edge ([#3152](https://github.com/andymai/brepkit/issues/3152)) ([0a00c8d](https://github.com/andymai/brepkit/commit/0a00c8db2793f62539486c2281863eb30064d070))
* **blend:** round rims past low walls and round bends tighter than the ball ([#3150](https://github.com/andymai/brepkit/issues/3150)) ([ea8f11a](https://github.com/andymai/brepkit/commit/ea8f11a38c9d9b6f0145e5a8845f414ed75f47ca))
* **blend:** round the corners of a rim that was rounded tighter ([#3149](https://github.com/andymai/brepkit/issues/3149)) ([8969b5f](https://github.com/andymai/brepkit/commit/8969b5fa1958dcd07de4055bb061ce32388a51d3))

## [4.12.26](https://github.com/andymai/brepkit/compare/v4.12.25...v4.12.26) (2026-12-31)


### Bug Fixes

* **blend:** end rounds on one section where plane walls bend by a hair ([#3145](https://github.com/andymai/brepkit/issues/3145)) ([e376291](https://github.com/andymai/brepkit/commit/e37629188f317809115c1883d95ee2d33947832f))

## [4.12.25](https://github.com/andymai/brepkit/compare/v4.12.24...v4.12.25) (2026-12-31)


### Performance

* **check:** read a solid's cheapest faces first for its exact volume ([#3134](https://github.com/andymai/brepkit/issues/3134)) ([8ac5bb1](https://github.com/andymai/brepkit/commit/8ac5bb1761f0776d7d06ae7a49885105c01db1b9))

## [4.12.24](https://github.com/andymai/brepkit/compare/v4.12.23...v4.12.24) (2026-12-31)


### Bug Fixes

* **topology:** read a short piece of a curve whose vertices stand off it ([#3156](https://github.com/andymai/brepkit/issues/3156)) ([c40517d](https://github.com/andymai/brepkit/commit/c40517df385e416e2891c21f99bc0a101e317c37))

## [4.12.23](https://github.com/andymai/brepkit/compare/v4.12.22...v4.12.23) (2026-12-31)


### Bug Fixes

* **blend:** end two rounds on the plane of a short step between them ([#3143](https://github.com/andymai/brepkit/issues/3143)) ([c54008e](https://github.com/andymai/brepkit/commit/c54008e86ec95d34c4a5282abcc1c5a6082b09bd))

## [4.12.22](https://github.com/andymai/brepkit/compare/v4.12.21...v4.12.22) (2026-12-31)


### Bug Fixes

* **algo:** trace a wall's own arc over just more than half a turn ([#3135](https://github.com/andymai/brepkit/issues/3135)) ([73af74d](https://github.com/andymai/brepkit/commit/73af74d036a6546c7d4f9a81bcfc5c9ffd68eb71))
* **blend:** a ball past the edge of a patch does not touch it ([#3155](https://github.com/andymai/brepkit/issues/3155)) ([9ddce57](https://github.com/andymai/brepkit/commit/9ddce578f627ad1faf051682209cc62dbfd4df21))
* **blend:** a contact cut on its wall's seam ends within its vertex ([#3157](https://github.com/andymai/brepkit/issues/3157)) ([96c68aa](https://github.com/andymai/brepkit/commit/96c68aa9bbba0bf78c6dfba55841719082665ccb))
* **blend:** end rounds that run on past a smooth edge at one vertex ([#3158](https://github.com/andymai/brepkit/issues/3158)) ([de278d7](https://github.com/andymai/brepkit/commit/de278d7df1262c7724ea94d9112213eed5e68d9b))
* **math:** drop a section's re-trace along a twisting curve ([#3153](https://github.com/andymai/brepkit/issues/3153)) ([09f0b21](https://github.com/andymai/brepkit/commit/09f0b21c2e473997c2c331064ca952c4aa85fbda))
* **tessellate:** count a repeated knot once where a span is cut unread ([#3147](https://github.com/andymai/brepkit/issues/3147)) ([32cdee5](https://github.com/andymai/brepkit/commit/32cdee54343fc7f47d86e781450256a5b0465b84))

## [4.12.21](https://github.com/andymai/brepkit/compare/v4.12.20...v4.12.21) (2026-12-30)


### Bug Fixes

* **io:** read an old export's edge back to its closed curve's start ([#3142](https://github.com/andymai/brepkit/issues/3142)) ([670ccd3](https://github.com/andymai/brepkit/commit/670ccd3bf2be8c1ed2d2f9dd8bfcf1802bd2d972))

## [4.12.20](https://github.com/andymai/brepkit/compare/v4.12.19...v4.12.20) (2026-12-30)


### Bug Fixes

* **algo:** cut a cylinder flush with a side exactly where it runs on to a spline wall ([#3129](https://github.com/andymai/brepkit/issues/3129)) ([dbe07b9](https://github.com/andymai/brepkit/commit/dbe07b92d0739490f838f5aa473ec0e17105c85b))
* **blend:** hand rounds over far along a shallow crease ([#3133](https://github.com/andymai/brepkit/issues/3133)) ([a574d86](https://github.com/andymai/brepkit/commit/a574d865fd9e8a60f2c7c98494c129aa5c4daa4b))
* **blend:** roll a round over a convex crease when its strip narrows ([#3116](https://github.com/andymai/brepkit/issues/3116)) ([de6c1f5](https://github.com/andymai/brepkit/commit/de6c1f59d2c7167cbf39a92181c9f659cee1c91f))
* **operations:** stop a tangent chain where a convex edge turns concave ([#3123](https://github.com/andymai/brepkit/issues/3123)) ([553090b](https://github.com/andymai/brepkit/commit/553090bf47b72cdfe076d517b2d5843793cf238c))

## [4.12.19](https://github.com/andymai/brepkit/compare/v4.12.18...v4.12.19) (2026-12-30)


### Bug Fixes

* **algo:** box a spindle torus band with its bulge ([#3117](https://github.com/andymai/brepkit/issues/3117)) ([64be533](https://github.com/andymai/brepkit/commit/64be533ef267cc4140debc0648863aa6b440038a))
* **algo:** drop a section's crumb past the edge it ends on ([#3126](https://github.com/andymai/brepkit/issues/3126)) ([8dd25a7](https://github.com/andymai/brepkit/commit/8dd25a75b643454fdea8247854534fc6fc3feafc))
* **algo:** run a section grazing into a corner of its faces on to it ([#3115](https://github.com/andymai/brepkit/issues/3115)) ([74a9eb8](https://github.com/andymai/brepkit/commit/74a9eb8366c1b0805a6d16b1c60dbac0053a554a))
* **io:** leave a ball's outline through its poles to its neighbours ([#3128](https://github.com/andymai/brepkit/issues/3128)) ([341b5cb](https://github.com/andymai/brepkit/commit/341b5cba41a2f03a938390e20a03da84b2d1582c))
* **math:** cut a plane whose normal is off unit on unit axes ([#3124](https://github.com/andymai/brepkit/issues/3124)) ([2a054e0](https://github.com/andymai/brepkit/commit/2a054e0fe17fbed877eaed74f20d4dd4c0f1592e))
* **operations:** mesh a corner whose edges end off their vertex as one point ([#3130](https://github.com/andymai/brepkit/issues/3130)) ([0c1d1dc](https://github.com/andymai/brepkit/commit/0c1d1dc0f8fb105bb371f4dc22b78ccd14435fe2))

## [4.12.18](https://github.com/andymai/brepkit/compare/v4.12.17...v4.12.18) (2026-12-28)


### Bug Fixes

* **offset:** keep cavities and oblique rims, and refuse invalid results ([#3093](https://github.com/andymai/brepkit/issues/3093)) ([a5c979f](https://github.com/andymai/brepkit/commit/a5c979f3ee23b0e24a3f44919ae56064dfda396a))

## [4.12.17](https://github.com/andymai/brepkit/compare/v4.12.16...v4.12.17) (2026-12-28)


### Bug Fixes

* **io,blend:** keep an imported edge that runs across its closed curve's start ([#3102](https://github.com/andymai/brepkit/issues/3102)) ([5dc58c2](https://github.com/andymai/brepkit/commit/5dc58c26546130315e40d54d4d8ebf0bb8040810))

## [4.12.16](https://github.com/andymai/brepkit/compare/v4.12.15...v4.12.16) (2026-12-28)


### Bug Fixes

* measure part-turn walls, spline bulges and opposite-bowing lofts ([#3088](https://github.com/andymai/brepkit/issues/3088)) ([3d14205](https://github.com/andymai/brepkit/commit/3d14205de7dbef1661f6525f9b4687b72d6037ef))

## [4.12.15](https://github.com/andymai/brepkit/compare/v4.12.14...v4.12.15) (2026-12-27)


### Bug Fixes

* round open rims on their own part and face wires by their winding ([#3089](https://github.com/andymai/brepkit/issues/3089)) ([84779d2](https://github.com/andymai/brepkit/commit/84779d2a3495db73784d99b26b483dc83a23f557))

## [4.12.14](https://github.com/andymai/brepkit/compare/v4.12.13...v4.12.14) (2026-12-27)


### Bug Fixes

* **blend,operations,offset:** correct rounds at rough corners and offsets of rounded rims ([#3078](https://github.com/andymai/brepkit/issues/3078)) ([d3b38d0](https://github.com/andymai/brepkit/commit/d3b38d0bda6ca89a7c33e8c2ec697e7177296ce6))

## [4.12.13](https://github.com/andymai/brepkit/compare/v4.12.12...v4.12.13) (2026-12-27)


### Bug Fixes

* **algo,math:** keep a boolean exact where edges touch or nearly meet ([#3077](https://github.com/andymai/brepkit/issues/3077)) ([a41a4c0](https://github.com/andymai/brepkit/commit/a41a4c07f6badb44c9bd3b89bed6bbf1bada812e))
* **geometry,heal,io:** keep a curve when it is recognized, converted or joined ([#3076](https://github.com/andymai/brepkit/issues/3076)) ([6c03ef5](https://github.com/andymai/brepkit/commit/6c03ef58c3987e3e41b535853cdba01890785666))
* **operations:** keep the exact cut of a closed B-spline wall ([#3075](https://github.com/andymai/brepkit/issues/3075)) ([f318bb1](https://github.com/andymai/brepkit/commit/f318bb15179093f2a3fc59bbe3080afda0b4af9c))
* **operations:** sweep a chain of edges along its own curves, mitred at its corners ([#3080](https://github.com/andymai/brepkit/issues/3080)) ([14ffdb5](https://github.com/andymai/brepkit/commit/14ffdb566c88a7ab4938aa91eaf3502cdeb6ba84))
* **operations:** sweep each profile edge on its own curve along any path ([#3073](https://github.com/andymai/brepkit/issues/3073)) ([1a6ff73](https://github.com/andymai/brepkit/commit/1a6ff738c86a3f414d0779a62641fbfae53dafe7))

## [4.12.12](https://github.com/andymai/brepkit/compare/v4.12.11...v4.12.12) (2026-12-21)


### Bug Fixes

* **algo:** cast a B-spline face's trim ray away from a pole at its last v row ([#3020](https://github.com/andymai/brepkit/issues/3020)) ([a864175](https://github.com/andymai/brepkit/commit/a864175e55829a38e4a0a579f3d4b72a68a8959f))
* **algo:** cut a section where a boundary edge crosses it within the crossing vertex's tolerance ([#2990](https://github.com/andymai/brepkit/issues/2990)) ([6c326cc](https://github.com/andymai/brepkit/commit/6c326cc8e0047b074826899ce79fe396b12869f5))
* **algo:** drop a coplanar run along the partner's own B-spline edge ([#2992](https://github.com/andymai/brepkit/issues/2992)) ([4a96396](https://github.com/andymai/brepkit/commit/4a96396152efdd2e2c92aa61ef3b4fde6b1148cd))
* **algo:** drop a ruling that crosses a B-spline wall where its face is trimmed away ([#2989](https://github.com/andymai/brepkit/issues/2989)) ([5e7cc92](https://github.com/andymai/brepkit/commit/5e7cc925b5a322db755ab0dd190d9145e39b21f4))
* **algo:** end a plane x cylinder section at a rim lying in the plane ([#3022](https://github.com/andymai/brepkit/issues/3022)) ([a89c25d](https://github.com/andymai/brepkit/commit/a89c25d24416d9875766ec95a3f78c6b483b08fe))
* **algo:** end a section at its crossing vertex within the vertex's tolerance ([#3027](https://github.com/andymai/brepkit/issues/3027)) ([665dfb7](https://github.com/andymai/brepkit/commit/665dfb7d97f5b967b3969be0dc1f12da5a950c15))
* **algo:** fuse two nearly opposite rods at a ball exactly ([#3056](https://github.com/andymai/brepkit/issues/3056)) ([077a2e5](https://github.com/andymai/brepkit/commit/077a2e50c2b54b1454df36acf56f3dcfe501834b))
* **algo:** keep a backwards-walked section piece on its vertices ([#3007](https://github.com/andymai/brepkit/issues/3007)) ([a336c40](https://github.com/andymai/brepkit/commit/a336c40dda088ce471a911f3f1f1a6f8af446305))
* **algo:** keep a torus's tangent circle exact against a plane face ([#3037](https://github.com/andymai/brepkit/issues/3037)) ([5964ccf](https://github.com/andymai/brepkit/commit/5964ccfe314aaaa9d660741441fc4d9c39b30696))
* **algo:** leave out a section's blocks that lie off its B-spline face's trim ([#2993](https://github.com/andymai/brepkit/issues/2993)) ([6a00214](https://github.com/andymai/brepkit/commit/6a002142e6877f568fca94f06e59b2650e1d2398))
* **algo:** link a B-spline section to an edge whose vertices its ends miss by a file's digits ([#3033](https://github.com/andymai/brepkit/issues/3033)) ([2da3d32](https://github.com/andymai/brepkit/commit/2da3d320af033610fc82fb1138d94b47dd865817))
* **algo:** pave a shared edge where a section ends inside it ([#2991](https://github.com/andymai/brepkit/issues/2991)) ([2ad0e5b](https://github.com/andymai/brepkit/commit/2ad0e5b25996aa8442f7e1144c0d1ddb76fec994))
* **algo:** run a sphere face's window to each pole its trim holds ([#3025](https://github.com/andymai/brepkit/issues/3025)) ([08a380f](https://github.com/andymai/brepkit/commit/08a380f4e179fe1270e6f15f23b345d34659caaa))
* **algo:** sample a cut-off cylinder corner inside it, close a loop split at a seam ([#3041](https://github.com/andymai/brepkit/issues/3041)) ([e717761](https://github.com/andymai/brepkit/commit/e7177612720ce949d6129ff3d7543e496996476c))
* **algo:** split a B-spline wall closed round v into bands ([#3028](https://github.com/andymai/brepkit/issues/3028)) ([e874863](https://github.com/andymai/brepkit/commit/e8748632b87b9f80bd7d647738b48023d3d8c1e6))
* **algo:** split a closed face at a section ringing it through its seam vertex ([#2988](https://github.com/andymai/brepkit/issues/2988)) ([3b6f154](https://github.com/andymai/brepkit/commit/3b6f154a74f84379c4af27c076a6dae6e3447f3a))
* **algo:** take two paves as one point within their vertices' tolerances ([#3026](https://github.com/andymai/brepkit/issues/3026)) ([0632a3d](https://github.com/andymai/brepkit/commit/0632a3dba6f8234b7837b33a574f23b81c552d0e))
* **blend:** end rounds that meet at a vertex but never reach each other ([#3038](https://github.com/andymai/brepkit/issues/3038)) ([605b2d8](https://github.com/andymai/brepkit/commit/605b2d8268d4318d62dcc7746aedda7e4f4a2faa))
* **blend:** fit a walked contact's pcurve within a wider band, or along its image ([#2985](https://github.com/andymai/brepkit/issues/2985)) ([9d1ec5b](https://github.com/andymai/brepkit/commit/9d1ec5bd3f46a9bcb2e05ca9519462d9adaf3efb))
* **blend:** fold doubled spokes and merge the planes a fillet left apart ([#3039](https://github.com/andymai/brepkit/issues/3039)) ([6d28d39](https://github.com/andymai/brepkit/commit/6d28d39c5a0875994df072ac94ab8797b4e5e21d))
* **blend:** hand rounds over at a slight kink in their walls ([#3030](https://github.com/andymai/brepkit/issues/3030)) ([7a5726b](https://github.com/andymai/brepkit/commit/7a5726b125aa0cacbc5b870e9cd1699ee1b7cdbb))
* **blend:** hand the ball over at a tangent wall from a round between two planes ([#3001](https://github.com/andymai/brepkit/issues/3001)) ([7a5726b](https://github.com/andymai/brepkit/commit/7a5726b125aa0cacbc5b870e9cd1699ee1b7cdbb))
* **blend:** hand the ball over where two rounds' walls meet tangentially ([#2995](https://github.com/andymai/brepkit/issues/2995)) ([5f72252](https://github.com/andymai/brepkit/commit/5f72252468edb26aa12fc3439ce1977925f68921))
* **blend:** keep a face's ear beyond a round's end when the contact lands on its corner ([#3016](https://github.com/andymai/brepkit/issues/3016)) ([96d58e8](https://github.com/andymai/brepkit/commit/96d58e8152b574770e6c1224f2c47a82dbf8f04b))
* **blend:** let Newton run a hair past a closed wall's seam before wrapping ([#3002](https://github.com/andymai/brepkit/issues/3002)) ([165efe6](https://github.com/andymai/brepkit/commit/165efe60a44379a277214978b2744c5cf8c366a1))
* **blend:** open a hole a round's contact runs along into the outline ([#3013](https://github.com/andymai/brepkit/issues/3013)) ([80d942a](https://github.com/andymai/brepkit/commit/80d942a4c04ad9109f797bab895a374d7ba4713c))
* **blend:** pass over the pieces of a cap edge beyond a curved cap's notch slab ([#2996](https://github.com/andymai/brepkit/issues/2996)) ([5b63e54](https://github.com/andymai/brepkit/commit/5b63e54eea4e501edc32adffa3245725edf204d5))
* **blend:** read a B-spline boundary edge piece by piece in the trim's check ([#3011](https://github.com/andymai/brepkit/issues/3011)) ([790fc1a](https://github.com/andymai/brepkit/commit/790fc1ab6e5d7fe4c9716dcb4d0d4c51c3da4653))
* **blend:** refuse a closed contact running off its curved face's outline ([#3004](https://github.com/andymai/brepkit/issues/3004)) ([16fbdf1](https://github.com/andymai/brepkit/commit/16fbdf1a5d689957a82a802245138dd52cf5aa5f))
* **blend:** set mixed corners back to the ball, and hand rounds over at kinks in steps ([#3031](https://github.com/andymai/brepkit/issues/3031)) ([7a5726b](https://github.com/andymai/brepkit/commit/7a5726b125aa0cacbc5b870e9cd1699ee1b7cdbb))
* **blend:** swallow a narrow ledge round the foot of a shaft rising from it ([#3015](https://github.com/andymai/brepkit/issues/3015)) ([de6abda](https://github.com/andymai/brepkit/commit/de6abda7fcd908e2721caf3770969abe568c14ea))
* **fillet:** round a circular rim arc over bores by cutting its section's ring ([#3049](https://github.com/andymai/brepkit/issues/3049)) ([1cf628c](https://github.com/andymai/brepkit/commit/1cf628c5faed0150d15d266a9cf3e26e28fd34f7))
* **io:** cut an edge running round a closed B-spline to its closure to its run ([#3018](https://github.com/andymai/brepkit/issues/3018)) ([1d9b730](https://github.com/andymai/brepkit/commit/1d9b73040eeda6866882b1f26e564e906aa1059a))
* **io:** read a B-spline edge's vertex gaps within the file's stated uncertainty ([#3005](https://github.com/andymai/brepkit/issues/3005)) ([413cd64](https://github.com/andymai/brepkit/commit/413cd647b0b93c6a91c8f357cc8d9b1c7d1f31ac))
* **io:** read a face on a revolved closed profile on the profile's one half ([#3003](https://github.com/andymai/brepkit/issues/3003)) ([a5a0561](https://github.com/andymai/brepkit/commit/a5a0561d40b802082f04fec4114b54118ea87659))
* **io:** turn a seamed loop that runs against every neighbour ([#3006](https://github.com/andymai/brepkit/issues/3006)) ([2bd1356](https://github.com/andymai/brepkit/commit/2bd1356c45c8bcbcd9b6c1dfa3f12e8c0b525a12))
* **math:** let a B-spline march take up to 2000 steps ([#3029](https://github.com/andymai/brepkit/issues/3029)) ([33c3e03](https://github.com/andymai/brepkit/commit/33c3e03a5fdd819c905bacc00a51d32e4b87271f))
* **operations:** chamfer a hole's whole rim by the frustum its bevels bound ([#3009](https://github.com/andymai/brepkit/issues/3009)) ([0476945](https://github.com/andymai/brepkit/commit/0476945ef5ccfcb39fcc59281bb569850ecf7ee1))
* **operations:** countersink a hole in a face with a B-spline edge ([#3010](https://github.com/andymai/brepkit/issues/3010)) ([93d16de](https://github.com/andymai/brepkit/commit/93d16dec08c428d0d78b2f239ee635af83140a20))
* **operations:** cut a straight round off at the wall past a narrowing face ([#3040](https://github.com/andymai/brepkit/issues/3040)) ([1cf628c](https://github.com/andymai/brepkit/commit/1cf628c5faed0150d15d266a9cf3e26e28fd34f7))
* **operations:** keep the vertex gaps a boolean's inputs already held ([#3008](https://github.com/andymai/brepkit/issues/3008)) ([665dfb7](https://github.com/andymai/brepkit/commit/665dfb7d97f5b967b3969be0dc1f12da5a950c15))
* **operations:** measure a rod or cone whose wall a fused tool's outline notches ([#3052](https://github.com/andymai/brepkit/issues/3052)) ([012a2c8](https://github.com/andymai/brepkit/commit/012a2c874f9bf010ca3c5a37c6a1981830243d6d))
* **operations:** measure an arc a plane face sees edge on ([#3047](https://github.com/andymai/brepkit/issues/3047)) ([ecc7ac6](https://github.com/andymai/brepkit/commit/ecc7ac63cf4f382dd553217f767b5f87a3d1a756)), closes [#2965](https://github.com/andymai/brepkit/issues/2965)
* **operations:** mesh a plane face pinched away from its vertices closed ([#3050](https://github.com/andymai/brepkit/issues/3050)) ([0dff4f8](https://github.com/andymai/brepkit/commit/0dff4f81e7df1ea448a9a70ef9ca4c5eaa538d70))
* **operations:** prove a short-wall round over a rim whose arc meets a corner ([#3014](https://github.com/andymai/brepkit/issues/3014)) ([c9cd6d1](https://github.com/andymai/brepkit/commit/c9cd6d1b84feea1a0986cbb44460e2cf88e30697))
* **operations:** read a chamfer chain's joins tangent to a file's digits as tangent ([#3017](https://github.com/andymai/brepkit/issues/3017)) ([3e34215](https://github.com/andymai/brepkit/commit/3e34215b1dfa99fcf5f27682a7ff7fba74ad4174))
* **operations:** read a tube's closing line from its surface when its knots are unclamped ([#2987](https://github.com/andymai/brepkit/issues/2987)) ([cf2f3ec](https://github.com/andymai/brepkit/commit/cf2f3ecd62a42c828469522f5c960e823900a538))
* **operations:** round overlapping straight edges by cutting their prisms ([#3032](https://github.com/andymai/brepkit/issues/3032)) ([1cf628c](https://github.com/andymai/brepkit/commit/1cf628c5faed0150d15d266a9cf3e26e28fd34f7))
* **operations:** split a closed B-spline wall in two where a notch across its seam comes out invalid ([#3046](https://github.com/andymai/brepkit/issues/3046)) ([566ff89](https://github.com/andymai/brepkit/commit/566ff89e87a0c7481d8ac49d0c94b01df8665bac))
* read a B-spline dome closing to a pole at both ends of its patch ([#3024](https://github.com/andymai/brepkit/issues/3024)) ([c7f94f4](https://github.com/andymai/brepkit/commit/c7f94f4b108084647e44f186b0a1f881f579f2b0))
* **tessellate:** leave a hole touching a round outline unrefined against ([#2986](https://github.com/andymai/brepkit/issues/2986)) ([067eb18](https://github.com/andymai/brepkit/commit/067eb18875a0a5344ff3f907e47d1d4f1abe8d50))
* **topology:** run a B-spline piece ending just short of its curve's end to a vertex off the other ([#2994](https://github.com/andymai/brepkit/issues/2994)) ([5cdb737](https://github.com/andymai/brepkit/commit/5cdb7377a966392227bbbb259e6bc5ed01c07eef))


### Performance

* **check:** skip a trimmed B-spline face's sides along constant v in its volume ([#3057](https://github.com/andymai/brepkit/issues/3057)) ([96eef6f](https://github.com/andymai/brepkit/commit/96eef6fe130485607f7ffb60e0f9b8573cf25411))

## [4.12.11](https://github.com/andymai/brepkit/compare/v4.12.10...v4.12.11) (2026-12-16)


### Bug Fixes

* **algo:** drop section pieces that repeat each other after a split ([#3048](https://github.com/andymai/brepkit/issues/3048)) ([109170a](https://github.com/andymai/brepkit/commit/109170a8ae760334550e2bb6232c68d9e6a3da50)), closes [#2964](https://github.com/andymai/brepkit/issues/2964)

## [4.12.10](https://github.com/andymai/brepkit/compare/v4.12.9...v4.12.10) (2026-12-16)


### Bug Fixes

* **operations:** read a spline's whole shape when a profile is swept ([#3045](https://github.com/andymai/brepkit/issues/3045)) ([312bc91](https://github.com/andymai/brepkit/commit/312bc91f1c2d23af4bbc234818190dfb3519cd86))

## [4.12.9](https://github.com/andymai/brepkit/compare/v4.12.8...v4.12.9) (2026-12-11)


### Bug Fixes

* **algo:** fuse two opposite rods at one ball exactly ([#3019](https://github.com/andymai/brepkit/issues/3019)) ([8521a64](https://github.com/andymai/brepkit/commit/8521a647e3ca2d83fa628a8eed8382735fcbee36))

## [4.12.8](https://github.com/andymai/brepkit/compare/v4.12.7...v4.12.8) (2026-12-09)


### Bug Fixes

* **algo:** count a closed section's start on a seam as one crossing ([#3000](https://github.com/andymai/brepkit/issues/3000)) ([4bde3ae](https://github.com/andymai/brepkit/commit/4bde3ae195938fb844a6fc2349fc6d7814880988))
* **wasm:** let a varying fillet radius run to zero at one end ([#2999](https://github.com/andymai/brepkit/issues/2999)) ([84f43a8](https://github.com/andymai/brepkit/commit/84f43a8916bcd4add9db16c9c3d67a0464beea8b))

## [4.12.7](https://github.com/andymai/brepkit/compare/v4.12.6...v4.12.7) (2026-12-03)


### Bug Fixes

* **blend:** roll a rim's round over the edge where a low wall ends ([#2983](https://github.com/andymai/brepkit/issues/2983)) ([17b29a5](https://github.com/andymai/brepkit/commit/17b29a5788a23d476d157ccbeec36d58f976b38b))

## [4.12.6](https://github.com/andymai/brepkit/compare/v4.12.5...v4.12.6) (2026-12-01)


### Bug Fixes

* **blend:** carry a walked round on to the plane wall of the round it meets ([#2976](https://github.com/andymai/brepkit/issues/2976)) ([4884f3b](https://github.com/andymai/brepkit/commit/4884f3b25c721a2697abaf721a1baeb5812181c8))

## [4.12.5](https://github.com/andymai/brepkit/compare/v4.12.4...v4.12.5) (2026-12-01)


### Bug Fixes

* **math:** project a point on a nearly flat cone along its generator ([#2781](https://github.com/andymai/brepkit/issues/2781)) ([a611ca3](https://github.com/andymai/brepkit/commit/a611ca3580d2655f7bcd4190bddfe97655becd97))

## [4.12.4](https://github.com/andymai/brepkit/compare/v4.12.3...v4.12.4) (2026-12-01)


### Bug Fixes

* **topology:** a B-spline piece ending at a vertex off its curve's end ends there ([#2765](https://github.com/andymai/brepkit/issues/2765)) ([e1b8440](https://github.com/andymai/brepkit/commit/e1b8440983a9aa528bd94aecf4cd020afbaa2612))

## [4.12.3](https://github.com/andymai/brepkit/compare/v4.12.2...v4.12.3) (2026-11-30)


### Bug Fixes

* **algo:** drop arcs of a closed rim already among a face's sections ([#2953](https://github.com/andymai/brepkit/issues/2953)) ([aff28f9](https://github.com/andymai/brepkit/commit/aff28f9cdf0c4dc317c5678c82fe04a5d187b905))
* **blend:** a walked end on a curved cap allows the cap's stand-off too ([#2961](https://github.com/andymai/brepkit/issues/2961)) ([25786a2](https://github.com/andymai/brepkit/commit/25786a2191a385061a755cd78585ee143ffa2eed))
* **io:** run a B-spline edge's curve onto vertices its writer left off it ([#2956](https://github.com/andymai/brepkit/issues/2956)) ([c9f0473](https://github.com/andymai/brepkit/commit/c9f0473d4356269559dd3455442fe1b13e2aade9))
* **operations:** answer a contained boolean by its containment when every exact path fails ([#2954](https://github.com/andymai/brepkit/issues/2954)) ([8d984a5](https://github.com/andymai/brepkit/commit/8d984a59d1eb9ffb362cbde01521d63d55bb0015))

## [4.12.2](https://github.com/andymai/brepkit/compare/v4.12.1...v4.12.2) (2026-11-30)


### Bug Fixes

* **algo:** take a short circular arc and the line between its ends for one block ([#2955](https://github.com/andymai/brepkit/issues/2955)) ([b2e933b](https://github.com/andymai/brepkit/commit/b2e933bea6b0460cf5724aec3eb16878faf0f955))

## [4.12.1](https://github.com/andymai/brepkit/compare/v4.12.0...v4.12.1) (2026-11-30)


### Bug Fixes

* **blend:** round a closed rim past its outline's tightest bend ([#2884](https://github.com/andymai/brepkit/issues/2884)) ([45eba27](https://github.com/andymai/brepkit/commit/45eba27fd72df17156c152b79a4878bdd2dce4a8))
* **operations,check:** revolve a dome or an egg as one wall, full or part turn ([#2942](https://github.com/andymai/brepkit/issues/2942)) ([dd23b01](https://github.com/andymai/brepkit/commit/dd23b0181efa26547fdb53aae9e6c8ca73bd859d))
* **operations:** revolve an ellipse or spline edge as one wall, full or part turn ([#2940](https://github.com/andymai/brepkit/issues/2940)) ([629f236](https://github.com/andymai/brepkit/commit/629f236b4c1eef4d7c6dc58a6fffbbbc96f7f703))


### Performance

* **check:** settle a B-spline face's volume at its partials' noise, and match its sides through their knots' rounding ([#2944](https://github.com/andymai/brepkit/issues/2944)) ([276b9df](https://github.com/andymai/brepkit/commit/276b9df6689e8f044ef57e9e49473b981230775d))

## [4.12.0](https://github.com/andymai/brepkit/compare/v4.11.62...v4.12.0) (2026-11-30)


### Features

* **operations:** chamfer a rim's convex arcs beside a block by cutting their bevel rings ([#2788](https://github.com/andymai/brepkit/issues/2788)) ([7cf55a0](https://github.com/andymai/brepkit/commit/7cf55a00f941e353e089199fa2cebfe5f45b2473))
* **operations:** chamfer separate straight edges by cutting their prisms ([#2784](https://github.com/andymai/brepkit/issues/2784)) ([ed73392](https://github.com/andymai/brepkit/commit/ed733926fe01ba416afa3029b9d853a54e5ad622))
* **operations:** round a cap's rim over walls shorter than the radius ([#2850](https://github.com/andymai/brepkit/issues/2850)) ([b781507](https://github.com/andymai/brepkit/commit/b78150761e0c0e3175b36740583d019879bc7cdd))


### Bug Fixes

* **algo:** cut a plane through rounds meeting in mitres ([#2846](https://github.com/andymai/brepkit/issues/2846)) ([edf1a9d](https://github.com/andymai/brepkit/commit/edf1a9d50c147c6b777443b1d1430265c7b4ec9f))
* **algo:** keep a holed plane face's section whose line crosses its outline beyond one end ([#2946](https://github.com/andymai/brepkit/issues/2946)) ([ae5ad13](https://github.com/andymai/brepkit/commit/ae5ad1317636eb67c0dca7321aec8e7c1fbc4e3d))
* **algo:** split a curved face's conic edges where sections end on them ([#2949](https://github.com/andymai/brepkit/issues/2949)) ([e3e841e](https://github.com/andymai/brepkit/commit/e3e841ec8689ce6cdd671f72551be6e670c91cbc))
* **algo:** split a plane face's B-spline boundary edges where sections end on them ([#2945](https://github.com/andymai/brepkit/issues/2945)) ([9af81b1](https://github.com/andymai/brepkit/commit/9af81b1d34ac61f898b6f8fff440d04990f0526b))
* **algo:** the halves of a closed B-spline wall lie on one surface ([#2764](https://github.com/andymai/brepkit/issues/2764)) ([de792f9](https://github.com/andymai/brepkit/commit/de792f9557d584001efba002729b5f870c396a3f))
* **blend:** round a closed rim whose curve meets itself at an angle ([#2876](https://github.com/andymai/brepkit/issues/2876)) ([a3c9f36](https://github.com/andymai/brepkit/commit/a3c9f3675daba8de3178a8ba65f4ef22fe3beb02))
* **io,algo:** read STEP hyperbola and parabola edges; bound cones by their edges' samples ([#2947](https://github.com/andymai/brepkit/issues/2947)) ([435809a](https://github.com/andymai/brepkit/commit/435809a3a2cf95d8de9263658ed26044249e35e3))
* **operations:** cover a short B-spline edge's vertex gap beside its curve's end ([#2914](https://github.com/andymai/brepkit/issues/2914)) ([e6b9d59](https://github.com/andymai/brepkit/commit/e6b9d5925bd6b545e50b1939623a03041e80c92b))
* **operations:** retry a boolean with B-spline walls closed round a turn split in two ([#2943](https://github.com/andymai/brepkit/issues/2943)) ([d09463c](https://github.com/andymai/brepkit/commit/d09463ceb04b6e0563230f0683af69650ae4a18a))
* **topology:** read a B-spline edge's ends within a file's tolerance at their projections ([#2905](https://github.com/andymai/brepkit/issues/2905)) ([2287fce](https://github.com/andymai/brepkit/commit/2287fce034fe270490e9925e3c1a999c6b95c6fe))

## [4.11.62](https://github.com/andymai/brepkit/compare/v4.11.61...v4.11.62) (2026-11-29)


### Bug Fixes

* **algo:** cut plane sections at a hole's rim, and read a touch at a section's end there ([#2925](https://github.com/andymai/brepkit/issues/2925)) ([d8874ad](https://github.com/andymai/brepkit/commit/d8874ad623c350a3f9292abe6499ad1975b721eb))
* **algo:** drop a section piece across a hole that the filler cut at the rim ([#2951](https://github.com/andymai/brepkit/issues/2951)) ([aed29eb](https://github.com/andymai/brepkit/commit/aed29ebd7f1ae4b472ca77de03911f325c774bf7))
* **blend:** merge a chamfer end's two coplanar faces at an inside corner ([#2808](https://github.com/andymai/brepkit/issues/2808)) ([a1dfa66](https://github.com/andymai/brepkit/commit/a1dfa6681cb8380b72180c99be671918e7355fa7))
* **blend:** mitre full rounds whose pinches meet on the sharp edge ([#2863](https://github.com/andymai/brepkit/issues/2863)) ([ad9d5eb](https://github.com/andymai/brepkit/commit/ad9d5eb28bd14c9237bb2c56075fe0e47900cce7))
* **blend:** read a wall's arcs by their own extent under a rim's round ([#2782](https://github.com/andymai/brepkit/issues/2782)) ([7f342ae](https://github.com/andymai/brepkit/commit/7f342ae1daba5c4154331be76709edbcd7489eab))
* **blend:** set walked rounds back to their common ball at a convex corner, and split curved junction spokes ([#2795](https://github.com/andymai/brepkit/issues/2795)) ([c9981fa](https://github.com/andymai/brepkit/commit/c9981fa6adfd1ae7c2ffb8f470ba0b02b9dc4379))
* **io:** read a curved face's outline as the loop that runs its seam both ways ([#2950](https://github.com/andymai/brepkit/issues/2950)) ([581e88e](https://github.com/andymai/brepkit/commit/581e88e1f93ee6cde79f6b9d70ede456b54929f9))
* **math:** keep a plane section near the faces it is kept for ([#2752](https://github.com/andymai/brepkit/issues/2752)) ([3617d24](https://github.com/andymai/brepkit/commit/3617d24b7bc7b3292de2bd2f42e6b9f8eaa11d1f))
* **math:** read a long chord's sag from the arc it spans, not its turn ([#2787](https://github.com/andymai/brepkit/issues/2787)) ([2a5b72f](https://github.com/andymai/brepkit/commit/2a5b72f6df3a6229c3226de39f6c33b91917e2f9))
* **operations:** follow a bore's wall through the circles it is split along ([#2783](https://github.com/andymai/brepkit/issues/2783)) ([de32b22](https://github.com/andymai/brepkit/commit/de32b228582e133c9f9fffadbae14f87f39f4a47))
* **topology:** read a B-spline loop's winding past a sample where a partial vanishes ([#2724](https://github.com/andymai/brepkit/issues/2724)) ([a8c9deb](https://github.com/andymai/brepkit/commit/a8c9deb14c6637c4c517cc5b9314f783d6b8ff12))


### Performance

* **check:** integrate a wall closed along u over its domain ([#2941](https://github.com/andymai/brepkit/issues/2941)) ([d277b99](https://github.com/andymai/brepkit/commit/d277b99b0d21106caf2246de9db0cc06df8f5de1))

## [4.11.61](https://github.com/andymai/brepkit/compare/v4.11.60...v4.11.61) (2026-11-26)


### Bug Fixes

* **algo,math:** prove B-spline section, edge and vertex tolerances, and merge arcs only on a proof ([#2921](https://github.com/andymai/brepkit/issues/2921)) ([81bce01](https://github.com/andymai/brepkit/commit/81bce01b8ab6d346a6d8e53337e878b2d46c0c2b))
* **operations:** read a crowded twisted patch's cells by a proved bound at its weights' pace ([#2929](https://github.com/andymai/brepkit/issues/2929)) ([7b54f4a](https://github.com/andymai/brepkit/commit/7b54f4a2a54d8020a353b00036cf021fa97d8edc))

## [4.11.60](https://github.com/andymai/brepkit/compare/v4.11.59...v4.11.60) (2026-11-26)


### Bug Fixes

* **algo:** cut a coplanar cap along its partner's ellipse rim at proved crossings ([#2913](https://github.com/andymai/brepkit/issues/2913)) ([d5a3251](https://github.com/andymai/brepkit/commit/d5a32518502a891a032d6295b70cd91cbc563b54))
* **math:** count each curve and surface fit's work before it runs, and refuse one past 1e9 ([#2923](https://github.com/andymai/brepkit/issues/2923)) ([9f6af0a](https://github.com/andymai/brepkit/commit/9f6af0a69f71dc0b36fdce2cc0c1c6a5575c6ab7))
* **operations:** refine B-spline face grids to the deflection, and refuse past the sample limits ([#2912](https://github.com/andymai/brepkit/issues/2912)) ([e2138b7](https://github.com/andymai/brepkit/commit/e2138b73103ab4779c500dbcb593c17b30552e34))

## [4.11.59](https://github.com/andymai/brepkit/compare/v4.11.58...v4.11.59) (2026-11-25)


### Bug Fixes

* **algo:** pave co-endpoint edges and find common blocks only on a whole-length proof ([#2902](https://github.com/andymai/brepkit/issues/2902)) ([57fa715](https://github.com/andymai/brepkit/commit/57fa715d440596aed0effaa0e58dca1b7f6c37f1))
* **math:** give every finite non-zero vector a length and a direction, at any scale ([#2904](https://github.com/andymai/brepkit/issues/2904)) ([0c57ee0](https://github.com/andymai/brepkit/commit/0c57ee0dd53b934eaebe75f39a4c1850ddd8ff62))
* **operations,algo:** hold no solid inside a B-spline-walled one it pokes out of, and end sections on rims ([#2899](https://github.com/andymai/brepkit/issues/2899)) ([b863d78](https://github.com/andymai/brepkit/commit/b863d78df55cd51df15b0b3256edc8a107a416b6))

## [4.11.58](https://github.com/andymai/brepkit/compare/v4.11.57...v4.11.58) (2026-11-25)


### Bug Fixes

* **algo:** cut a rod against an elliptic wall on exact rulings, and refuse an N-way fuse with an unpaired edge ([#2879](https://github.com/andymai/brepkit/issues/2879)) ([fb27c8d](https://github.com/andymai/brepkit/commit/fb27c8d6dad32f4b9eb898250ab4218d888eadc1))
* **math,algo,operations:** a box never hides a point that is not finite, and no box panics ([#2898](https://github.com/andymai/brepkit/issues/2898)) ([33c7b56](https://github.com/andymai/brepkit/commit/33c7b5637f0c8116a688101ab96c0064176d08af))

## [4.11.57](https://github.com/andymai/brepkit/compare/v4.11.56...v4.11.57) (2026-11-25)


### Bug Fixes

* **wasm,topology,math:** check each batch arm's sizes, coordinates and counts as its binding does ([#2887](https://github.com/andymai/brepkit/issues/2887)) ([c493507](https://github.com/andymai/brepkit/commit/c4935072390caa23773c19bf832ec4bccfd3d19f))

## [4.11.56](https://github.com/andymai/brepkit/compare/v4.11.55...v4.11.56) (2026-11-25)


### Bug Fixes

* **algo:** split a face by two curves through the same ends and middle ([#2871](https://github.com/andymai/brepkit/issues/2871)) ([9da5c42](https://github.com/andymai/brepkit/commit/9da5c42db0ce5d2a8804ad6be59d8949b2246d0a))

## [4.11.55](https://github.com/andymai/brepkit/compare/v4.11.54...v4.11.55) (2026-11-25)


### Bug Fixes

* **operations,io,math,wasm:** bound mesh samples, JS sizes and counts, and points read from files ([#2859](https://github.com/andymai/brepkit/issues/2859)) ([02ac534](https://github.com/andymai/brepkit/commit/02ac534c80e47993472c1d1c5fdcc3e8ef2cae96))

## [4.11.54](https://github.com/andymai/brepkit/compare/v4.11.53...v4.11.54) (2026-11-25)


### Bug Fixes

* **algo:** prove a NURBS surface's sides apart, and keep a crossing of a NURBS face only inside its pcurves ([#2841](https://github.com/andymai/brepkit/issues/2841)) ([57892c6](https://github.com/andymai/brepkit/commit/57892c62e05fa7194200065b865b6452e9a2ffe3))
* **operations:** refuse a chamfer chain that no chamfer fits, for its cause ([#2865](https://github.com/andymai/brepkit/issues/2865)) ([017e343](https://github.com/andymai/brepkit/commit/017e343384437f71e1cc3cc340b336cc29335039))

## [4.11.53](https://github.com/andymai/brepkit/compare/v4.11.52...v4.11.53) (2026-11-25)


### Bug Fixes

* **algo:** keep an arc and the rest of its circle apart in the section dedup and common blocks ([#2855](https://github.com/andymai/brepkit/issues/2855)) ([bfc99db](https://github.com/andymai/brepkit/commit/bfc99db98e6b66e040f7a7a7504da70172a9025d))

## [4.11.52](https://github.com/andymai/brepkit/compare/v4.11.51...v4.11.52) (2026-11-25)


### Bug Fixes

* **algo,operations:** prove pcurves for B-spline faces in each GFA store, so phase EF boxes a piece by the piece ([#2852](https://github.com/andymai/brepkit/issues/2852)) ([5169f0d](https://github.com/andymai/brepkit/commit/5169f0d00a226c1df66471a4dfe69cc35575c54b))

## [4.11.51](https://github.com/andymai/brepkit/compare/v4.11.50...v4.11.51) (2026-11-25)


### Bug Fixes

* **algo,operations:** give a straight pcurve only under a 3D bound, and refuse a fuse result that breaks Euler ([#2825](https://github.com/andymai/brepkit/issues/2825)) ([9e65ab5](https://github.com/andymai/brepkit/commit/9e65ab5ee856aa85e48ea12f1e921d5cf8817c6a))
* **algo:** cut a whole circle on a plane face where another section meets it, not peel it as a cap ([#2845](https://github.com/andymai/brepkit/issues/2845)) ([ac7dade](https://github.com/andymai/brepkit/commit/ac7dade667fae975d02d0ef1ba1dd3ef7d7cb4d5))
* **algo:** keep an arc apart from the line between its ends in the plane arrangement ([#2837](https://github.com/andymai/brepkit/issues/2837)) ([4af2de9](https://github.com/andymai/brepkit/commit/4af2de9f2635d8272c5eb6f6ef5907b401ac8e43))
* **math,io,wasm,operations:** refuse NaN and huge sizes, check analytic geometry on load and in wasm, and refuse a face too far out to mesh ([#2834](https://github.com/andymai/brepkit/issues/2834)) ([78c85b2](https://github.com/andymai/brepkit/commit/78c85b2aa0ca1d47351d518ab34d0aab0f6e9850))

## [4.11.50](https://github.com/andymai/brepkit/compare/v4.11.49...v4.11.50) (2026-11-24)


### Bug Fixes

* **algo:** find an edge's crossings of a ring face exactly, and box a NURBS face by its control points, in phase EF ([#2815](https://github.com/andymai/brepkit/issues/2815)) ([16993cf](https://github.com/andymai/brepkit/commit/16993cf34ab48cb3ce0e7e8726ff6f5d5f4dac0f))
* **algo:** split a ball face that holds a pole of every chart about the pole it holds ([#2798](https://github.com/andymai/brepkit/issues/2798)) ([ced51c1](https://github.com/andymai/brepkit/commit/ced51c1373683f88cbb9f30cc4603b6f1151dc22))

## [4.11.49](https://github.com/andymai/brepkit/compare/v4.11.48...v4.11.49) (2026-11-24)


### Bug Fixes

* **io,operations:** refuse malformed NURBS on load, and report an edge whose curve misses its vertex ([#2807](https://github.com/andymai/brepkit/issues/2807)) ([9f8aed4](https://github.com/andymai/brepkit/commit/9f8aed488e33b8d2d48ba7208cf7ea9609daf600))

## [4.11.48](https://github.com/andymai/brepkit/compare/v4.11.47...v4.11.48) (2026-11-24)


### Bug Fixes

* **algo:** box a curved face by all of it in phase EF, and read a ball face's side only where its wire lies there ([#2791](https://github.com/andymai/brepkit/issues/2791)) ([90c13b1](https://github.com/andymai/brepkit/commit/90c13b1328970153b08310e077ddb9a54e4b514e))

## [4.11.47](https://github.com/andymai/brepkit/compare/v4.11.46...v4.11.47) (2026-11-24)


### Bug Fixes

* **math:** prove that the marcher's seeds reach every part of a section, or refuse ([#2790](https://github.com/andymai/brepkit/issues/2790)) ([1fedae6](https://github.com/andymai/brepkit/commit/1fedae6dc6724d26553742298ead18d590f93f90))

## [4.11.46](https://github.com/andymai/brepkit/compare/v4.11.45...v4.11.46) (2026-11-24)


### Bug Fixes

* **math:** march each section branch by its curvature and close loops only from the seed's side, and place the fit's first points by its miss ([#2777](https://github.com/andymai/brepkit/issues/2777)) ([53dc48d](https://github.com/andymai/brepkit/commit/53dc48d05256943b79eaf5b047f0becc07e86462))
* **operations,algo:** bound make_sphere's hemispheres by one circle at the equator ([#2786](https://github.com/andymai/brepkit/issues/2786)) ([39a174d](https://github.com/andymai/brepkit/commit/39a174ddb6e61d1469fd83c9ab5dd012c1be3e5f))

## [4.11.45](https://github.com/andymai/brepkit/compare/v4.11.44...v4.11.45) (2026-11-23)


### Bug Fixes

* **algo:** trace crossing circles on a plane face, cut sections at a notched wall's edge, and split a ball face round a pole ([#2775](https://github.com/andymai/brepkit/issues/2775)) ([07356e9](https://github.com/andymai/brepkit/commit/07356e9808f87e0e8dfefae525f880565bd1a3b6))
* **check,operations:** report a wire's self-crossing only where it crosses, check pcurves against their edges, and report a malformed pcurve ([#2769](https://github.com/andymai/brepkit/issues/2769)) ([698785d](https://github.com/andymai/brepkit/commit/698785d2676e82135d031f61df95d3100e6e2b31))

## [4.11.44](https://github.com/andymai/brepkit/compare/v4.11.43...v4.11.44) (2026-11-23)


### Bug Fixes

* **algo:** fuse nearly opposite rods at a ball exactly or refuse, and cut sections where three faces meet in fuse_n ([#2759](https://github.com/andymai/brepkit/issues/2759)) ([46aa427](https://github.com/andymai/brepkit/commit/46aa4279d14805f90b799d15c3d29c29605689e9))
* **check,blend:** report a face wire that runs twice round its surface, and cap a round's corner below a right angle ([#2756](https://github.com/andymai/brepkit/issues/2756)) ([df69ed2](https://github.com/andymai/brepkit/commit/df69ed2412df9d6f25808933944cca080fdb58cd))
* **math:** bound a marched section's fit off both surfaces, start each march on the curve, and fit plane-torus sections faster ([#2749](https://github.com/andymai/brepkit/issues/2749)) ([c1cf9e4](https://github.com/andymai/brepkit/commit/c1cf9e44790b287f134284d8ec9bd9f3f8523eec))
* **operations:** bound a torus face along its axis by one point per extreme circle, and drop a lone sample beside an edge's end before the mesh weld ([#2767](https://github.com/andymai/brepkit/issues/2767)) ([b3e0949](https://github.com/andymai/brepkit/commit/b3e0949ad6b8aeb8e2ed1f93ad64b34d932cf867))

## [4.11.43](https://github.com/andymai/brepkit/compare/v4.11.42...v4.11.43) (2026-11-23)


### Bug Fixes

* **algo:** fuse two rods that end at one ball's centre exactly in every pose of their sweep ([#2743](https://github.com/andymai/brepkit/issues/2743)) ([983826f](https://github.com/andymai/brepkit/commit/983826f72aceb6fdb9bbc17d03eb21d65e62343b))
* **operations,blend:** chamfer a union's ridge across a cap left in pieces, and round a ring's cut rim on its torus ([#2744](https://github.com/andymai/brepkit/issues/2744)) ([dc041e9](https://github.com/andymai/brepkit/commit/dc041e9ee079cc70be54301db922791e0a17be55))

## [4.11.42](https://github.com/andymai/brepkit/compare/v4.11.41...v4.11.42) (2026-11-23)


### Bug Fixes

* **operations:** give a boolean with an empty operand its trivial result, drop a piece inside the tool from a cut per piece, and mesh two rod footprints closed ([#2738](https://github.com/andymai/brepkit/issues/2738)) ([37cca01](https://github.com/andymai/brepkit/commit/37cca0173383553694f904d9a840f4f44e9b6883))

## [4.11.41](https://github.com/andymai/brepkit/compare/v4.11.40...v4.11.41) (2026-11-23)


### Bug Fixes

* **algo,operations:** score every step of the random sweep, and fix the three wrong results it finds ([#2731](https://github.com/andymai/brepkit/issues/2731)) ([6a07a49](https://github.com/andymai/brepkit/commit/6a07a49a0e9feb3043fbb591f98d5fe0978c381b))
* **math,algo,operations:** cut a taper pin's hole exactly in every pose, keep crossings and touches apart, and put a long ellipse's crossings on their plane ([#2735](https://github.com/andymai/brepkit/issues/2735)) ([0f032a2](https://github.com/andymai/brepkit/commit/0f032a2fb9cd0d4e6c626ca9757667485e596798))
* **operations,blend:** chamfer a fused L's rim across its flat seams, and round a rim whose contact crosses between two faces of one surface ([#2729](https://github.com/andymai/brepkit/issues/2729)) ([3ae95d8](https://github.com/andymai/brepkit/commit/3ae95d818f907c0408f418b1beb38e2220dfd27c))

## [4.11.40](https://github.com/andymai/brepkit/compare/v4.11.39...v4.11.40) (2026-11-23)


### Bug Fixes

* **algo:** read a long piece's run in u along it in the face trace and the seam split, a torus section's run in v, and a spline walk by proof ([#2722](https://github.com/andymai/brepkit/issues/2722)) ([861fff4](https://github.com/andymai/brepkit/commit/861fff4cae7250db2785a8a52921002762882b1e))
* **check,operations:** mesh a plane face by its whole area's winding, close the boundary integral's loops, and check overlap and revolve on curved surfaces ([#2725](https://github.com/andymai/brepkit/issues/2725)) ([a51fe32](https://github.com/andymai/brepkit/commit/a51fe326fe337897609d4a57d4d95610b08fc01c))
* **math,algo,operations:** fuse a hang tab through a funnel's torus lip, and a lip that leans off its axis, exactly ([#2716](https://github.com/andymai/brepkit/issues/2716)) ([5719c39](https://github.com/andymai/brepkit/commit/5719c390f6bbce91da41779eb80e96a7eb29d50d))

## [4.11.39](https://github.com/andymai/brepkit/compare/v4.11.38...v4.11.39) (2026-11-23)


### Bug Fixes

* **blend,operations:** refuse an open fillet_variable rebuild, retry a variable round across flat seams, and speed the run-up planner ([#2719](https://github.com/andymai/brepkit/issues/2719)) ([da0211a](https://github.com/andymai/brepkit/commit/da0211affa40a8542373e847379710223431a874))

## [4.11.38](https://github.com/andymai/brepkit/compare/v4.11.37...v4.11.38) (2026-11-22)


### Bug Fixes

* **algo:** keep split arcs and long section pieces on the turn they run, and split a lens at any crossing ([#2691](https://github.com/andymai/brepkit/issues/2691)) ([06de75b](https://github.com/andymai/brepkit/commit/06de75bf36182815a447596fb2e41db1e6ad815f))
* **blend,check,operations:** round a pocket wall into a bore and a fused L's rim, and refuse a walking fillet that leaves an invalid solid ([#2701](https://github.com/andymai/brepkit/issues/2701)) ([1d14937](https://github.com/andymai/brepkit/commit/1d14937ba6685863157a49e1d326c724e0bd30ef))

## [4.11.37](https://github.com/andymai/brepkit/compare/v4.11.36...v4.11.37) (2026-11-22)


### Bug Fixes

* **algo,heal,operations,check:** read a closed section's run in u, keep a bored ball's halves apart, and seam a band before a boolean ([#2694](https://github.com/andymai/brepkit/issues/2694)) ([a40c22f](https://github.com/andymai/brepkit/commit/a40c22fe9e6cd50c3481dac4a7c5979a33280c50))
* **algo,operations:** read a whole rim in one edge as one turn, and box pieces by their faces when testing nesting ([#2699](https://github.com/andymai/brepkit/issues/2699)) ([45ed878](https://github.com/andymai/brepkit/commit/45ed8781ccc548087d4abc3083662fbfa88b8651))
* **algo:** read an edge nearly tangent to a surface as one touch, and keep the short arcs of a long thin ellipse ([#2709](https://github.com/andymai/brepkit/issues/2709)) ([5d2127d](https://github.com/andymai/brepkit/commit/5d2127d75e17452044edda17397bc0cb5045946f))
* **math,check:** measure a block with a long D-shaped hole, a closed B-spline wall and a torus corner alike in every pose ([#2696](https://github.com/andymai/brepkit/issues/2696)) ([ba5d033](https://github.com/andymai/brepkit/commit/ba5d0334de448af1bd9897ab318d250a9862dcd5))
* **operations,blend:** chamfer builds the same topology on every run, and the hole guard skips a face with no hole ([#2688](https://github.com/andymai/brepkit/issues/2688)) ([73017d0](https://github.com/andymai/brepkit/commit/73017d02ea1afb0baf036537852e2ba7287eb886))
* **operations,blend:** close a swallowed round's notch mesh, refuse a revolve across its axis, and round a rim across a ball's equator ([#2705](https://github.com/andymai/brepkit/issues/2705)) ([5d2dae8](https://github.com/andymai/brepkit/commit/5d2dae84077f69286625058d1bda655339255228))

## [4.11.36](https://github.com/andymai/brepkit/compare/v4.11.35...v4.11.36) (2026-11-22)


### Bug Fixes

* **algo:** cut wide windows and U-shaped solids through a tube's wall, and a slanted rod against a half-space through its seam, exactly ([#2683](https://github.com/andymai/brepkit/issues/2683)) ([15f4b78](https://github.com/andymai/brepkit/commit/15f4b78314abdf128b706550603b1f945f71a002))
* **algo:** fit cylinder pcurves at 3D chord lengths, carry a turned section's pcurve, and read closed rims by their traversal ([#2678](https://github.com/andymai/brepkit/issues/2678)) ([1969452](https://github.com/andymai/brepkit/commit/1969452f0271995e5665d3d0f5a6e89dd0bdc650))
* **math,algo:** fit plane-torus sections to 1e-9, split half rings and turned grooves exactly, and keep a ring whole where a cone rests on it ([#2673](https://github.com/andymai/brepkit/issues/2673)) ([24612cb](https://github.com/andymai/brepkit/commit/24612cbb3ad058b58524746238d5b720bf8789e8))

## [4.11.35](https://github.com/andymai/brepkit/compare/v4.11.34...v4.11.35) (2026-11-22)


### Bug Fixes

* **algo,operations:** mesh seamless ball faces and lobe holes, read a ball face's extent by its wires, and close thin ball faces ([#2679](https://github.com/andymai/brepkit/issues/2679)) ([8a63d77](https://github.com/andymai/brepkit/commit/8a63d77c663d89247e82ecb1c4223a9b8ebe61df))
* **blend:** build concave rounds before the convex rounds they meet at a corner ([#2681](https://github.com/andymai/brepkit/issues/2681)) ([c7f7717](https://github.com/andymai/brepkit/commit/c7f7717a74b27c17019479edb77be9a90a3f0e46))

## [4.11.34](https://github.com/andymai/brepkit/compare/v4.11.33...v4.11.34) (2026-11-22)


### Bug Fixes

* **algo,math:** nest wall loops per loop, link split rim sections all or nothing, and bound curve-surface spans by their nets ([#2658](https://github.com/andymai/brepkit/issues/2658)) ([9d1b09a](https://github.com/andymai/brepkit/commit/9d1b09a6a3c64b5b23cccf2bdda52f9867e90869))
* **algo:** keep a ball's cavity a cavity, read rulings on a notched wall against its loops, and give a sphere face's holes to the loops round them ([#2671](https://github.com/andymai/brepkit/issues/2671)) ([1b61f91](https://github.com/andymai/brepkit/commit/1b61f91140686e0944e92320d52c39a8378a92bf))
* **blend,operations,check:** chamfer pocket rims, closed B-spline rims, pole contacts and lens ridges exactly ([#2654](https://github.com/andymai/brepkit/issues/2654)) ([9c190c3](https://github.com/andymai/brepkit/commit/9c190c3cb978637f688745ddd813b41181d8cf3b))
* **blend:** register fillet contact pcurves along their edges, round ball rims past the equator, and walk fast and near-parallel rounds ([#2672](https://github.com/andymai/brepkit/issues/2672)) ([b65d26a](https://github.com/andymai/brepkit/commit/b65d26a7d984e823f64874579405b655e36544d0))
* **io,math,operations,algo:** read STL sides by vertex order, end CDT flip cycles, and put sphere bands on their spheres ([#2655](https://github.com/andymai/brepkit/issues/2655)) ([a173f07](https://github.com/andymai/brepkit/commit/a173f078af567e8cdb7654fd27cdeb65973cac18))


### Performance

* **operations:** mesh a solid with less hashing in its shared passes ([#2677](https://github.com/andymai/brepkit/issues/2677)) ([4a5cbbb](https://github.com/andymai/brepkit/commit/4a5cbbb497bfc4cb02e1db275d9a1a50531f9679))

## [4.11.33](https://github.com/andymai/brepkit/compare/v4.11.32...v4.11.33) (2026-11-22)


### Bug Fixes

* **blend,algo,operations,io,topology:** fillet, boolean, STEP and volume fixes from [#2639](https://github.com/andymai/brepkit/issues/2639) to [#2645](https://github.com/andymai/brepkit/issues/2645) ([#2646](https://github.com/andymai/brepkit/issues/2646)) ([b8c7dc6](https://github.com/andymai/brepkit/commit/b8c7dc6bd87cfb23e86b2e0ff5a42de4f81aa657))

## [4.11.32](https://github.com/andymai/brepkit/compare/v4.11.31...v4.11.32) (2026-11-17)


### Bug Fixes

* **algo:** fuse a strut into a bore under its window exactly ([#2626](https://github.com/andymai/brepkit/issues/2626)) ([fd67303](https://github.com/andymai/brepkit/commit/fd67303b0795550a63e28d2b970ea692226b0988))
* **algo:** fuse a yoke onto a stepped flange exactly ([#2623](https://github.com/andymai/brepkit/issues/2623)) ([74d304e](https://github.com/andymai/brepkit/commit/74d304e4f8bf0d8da7893a51c5e25a0178d0288a))

## [4.11.31](https://github.com/andymai/brepkit/compare/v4.11.30...v4.11.31) (2026-11-17)


### Bug Fixes

* **algo:** end a box wall's torus loop at the torus face's rims ([#2584](https://github.com/andymai/brepkit/issues/2584)) ([c46825f](https://github.com/andymai/brepkit/commit/c46825f3c9e8a0893f57dfcc609a4b021da319a5))
* **algo:** fuse a funnel's torus lip and a cup's lug exactly ([#2601](https://github.com/andymai/brepkit/issues/2601)) ([b8c67be](https://github.com/andymai/brepkit/commit/b8c67be755a59fb9c0c54643677f4f6d32a1e8ed))
* **algo:** fuse struts across a cylinder's seam and struts that start at one point exactly ([#2597](https://github.com/andymai/brepkit/issues/2597)) ([382bf3e](https://github.com/andymai/brepkit/commit/382bf3e4ea05ae72b140a33ce3baa041e5eb9121))
* **algo:** fuse two rods at one ball and a second ball across a flat ring exactly ([#2583](https://github.com/andymai/brepkit/issues/2583)) ([b3188d0](https://github.com/andymai/brepkit/commit/b3188d0d86b5da8219747b71df127c7aa24baa01))
* **algo:** keep the cylinder classifier off a solid with a cone ([#2614](https://github.com/andymai/brepkit/issues/2614)) ([eeb097a](https://github.com/andymai/brepkit/commit/eeb097a3c14d41b5031fd68e992224ee00864a17))
* **blend:** build two rounds of different radii that cross at a corner ([#2611](https://github.com/andymai/brepkit/issues/2611)) ([3a1535d](https://github.com/andymai/brepkit/commit/3a1535d5359b52bc6c466b7b8cbf81cf696bc042))
* **blend:** build two rounds that cross past a short edge ([#2590](https://github.com/andymai/brepkit/issues/2590)) ([bf4209b](https://github.com/andymai/brepkit/commit/bf4209b96eb99cbcd17d3c938efaff3f32b1a455))
* **check:** bound a B-spline drawing's stretch over each chord ([#2606](https://github.com/andymai/brepkit/issues/2606)) ([6b6fe1d](https://github.com/andymai/brepkit/commit/6b6fe1d8bfeb05e2e5436ea9fd6b9fe05a231e51))
* **io:** pair each surface with itself where two cross at an edge ([#2602](https://github.com/andymai/brepkit/issues/2602)) ([9506f9d](https://github.com/andymai/brepkit/commit/9506f9d2b47ba7e393eaeb4648eac8592318eafe)), closes [#2576](https://github.com/andymai/brepkit/issues/2576)
* **math,algo:** keep a solid that notches a cone's base rim exact at every angle ([#2586](https://github.com/andymai/brepkit/issues/2586)) ([c552087](https://github.com/andymai/brepkit/commit/c552087388016fa61776a67a8d0caeede66dcf8a))


### Performance

* **measure:** integrate a solid's faces on all cores ([#2612](https://github.com/andymai/brepkit/issues/2612)) ([cbbceaf](https://github.com/andymai/brepkit/commit/cbbceaf0f571cd8be230d5ab5735b4a0bcc18e20))
* **tessellate:** mesh fillet corners and stripes as structured patches ([#2625](https://github.com/andymai/brepkit/issues/2625)) ([54db542](https://github.com/andymai/brepkit/commit/54db542fafd0e678f95d253b8f37855c4f020f8c)), closes [#2515](https://github.com/andymai/brepkit/issues/2515)

## [4.11.30](https://github.com/andymai/brepkit/compare/v4.11.29...v4.11.30) (2026-11-17)


### Bug Fixes

* **algo:** separate paths that weld together, and the two sides of a thin lens ([#2579](https://github.com/andymai/brepkit/issues/2579)) ([b25bef8](https://github.com/andymai/brepkit/commit/b25bef89f74a89a095ca0ef7485d5ebf114a91f7)), closes [#2550](https://github.com/andymai/brepkit/issues/2550) [#2554](https://github.com/andymai/brepkit/issues/2554)
* **io:** pair the triangles round a shared edge again after a turn ([#2580](https://github.com/andymai/brepkit/issues/2580)) ([d6ae204](https://github.com/andymai/brepkit/commit/d6ae204d4638a07037b3da4dda91122111474870)), closes [#2510](https://github.com/andymai/brepkit/issues/2510)
* **operations:** blend a chain that turns a corner or hooks back, instead of refusing it ([#2591](https://github.com/andymai/brepkit/issues/2591)) ([bb04eb2](https://github.com/andymai/brepkit/commit/bb04eb20ebbbe445c0ca06a6190838dd51ed091f))
* **operations:** chamfer round edges with two distances and end chains on slanted planes ([#2571](https://github.com/andymai/brepkit/issues/2571)) ([08d5be5](https://github.com/andymai/brepkit/commit/08d5be5b672ed71f587d99c135fc7aed07a37bc3))
* **tessellate:** keep a shell's free rim out of the boundary weld ([#2569](https://github.com/andymai/brepkit/issues/2569)) ([3c8d110](https://github.com/andymai/brepkit/commit/3c8d1104a2b9fd95f3e8d4d4bca4d978e30bf56a)), closes [#2548](https://github.com/andymai/brepkit/issues/2548)

## [4.11.29](https://github.com/andymai/brepkit/compare/v4.11.28...v4.11.29) (2026-11-17)


### Bug Fixes

* **algo,operations:** keep a spherical cap's seam to its pole ([#2561](https://github.com/andymai/brepkit/issues/2561)) ([c9f7aed](https://github.com/andymai/brepkit/commit/c9f7aed150eb6e3a409874fc2bd26fc249b034bc))
* **algo:** cut a rod's torus groove exactly across its seam and its middle ([#2575](https://github.com/andymai/brepkit/issues/2575)) ([4311993](https://github.com/andymai/brepkit/commit/4311993890f36b95d9075d99a4a9a0250305ec28))
* **algo:** keep a conic leaf that crosses a plane out of the plane's face ([#2572](https://github.com/andymai/brepkit/issues/2572)) ([03c48a5](https://github.com/andymai/brepkit/commit/03c48a540574cfe583cde2ba7475b4a8374ef624))
* **algo:** read a plane face's outer wire on its arcs for EF crossings ([#2566](https://github.com/andymai/brepkit/issues/2566)) ([38db3e9](https://github.com/andymai/brepkit/commit/38db3e918c2af1e2895c56d78356a4b6db7af71e))
* **heal:** join straight edges a fuse leaves in pieces across the whole solid ([#2562](https://github.com/andymai/brepkit/issues/2562)) ([1fc2bdd](https://github.com/andymai/brepkit/commit/1fc2bdd04d75d384bebdac26c6c0372329d3d92e))
* **heal:** leave a slit's pieces alone when joining split edges ([#2567](https://github.com/andymai/brepkit/issues/2567)) ([f6c1c56](https://github.com/andymai/brepkit/commit/f6c1c56be5ae0e63c4fc8b99da23b4d8fa5f97e5))
* **math:** refuse a control point at infinity after a knot insertion ([#2564](https://github.com/andymai/brepkit/issues/2564)) ([ad7e21b](https://github.com/andymai/brepkit/commit/ad7e21b44f4e44c2a1001d4fa63c6e781eec7f68))
* **tessellate:** keep the CDT grid off a face's constrained edges ([#2582](https://github.com/andymai/brepkit/issues/2582)) ([cd1cfa0](https://github.com/andymai/brepkit/commit/cd1cfa015a50c8d8493edb318fc4bf324347a631))


### Performance

* **tessellate:** mesh a filleted box in half the time ([#2581](https://github.com/andymai/brepkit/issues/2581)) ([84770d9](https://github.com/andymai/brepkit/commit/84770d94bd74b8f255fa83ba9da87dff85e7f0a0))

## [4.11.28](https://github.com/andymai/brepkit/compare/v4.11.27...v4.11.28) (2026-11-16)


### Performance

* **topology:** keep the faces of each edge as the topology is built ([#2559](https://github.com/andymai/brepkit/issues/2559)) ([5ea81ac](https://github.com/andymai/brepkit/commit/5ea81acdac09bb0b2641b0b9cbe3d92fd0e6aeba)), closes [#2456](https://github.com/andymai/brepkit/issues/2456)

## [4.11.27](https://github.com/andymai/brepkit/compare/v4.11.26...v4.11.27) (2026-11-16)


### Bug Fixes

* **algo:** cut a flat through a torus groove on a rod exactly ([#2543](https://github.com/andymai/brepkit/issues/2543)) ([84b2954](https://github.com/andymai/brepkit/commit/84b2954f745236cd7bc916178a7d20b1afa2cbbd))
* **math:** prove a surface projection is the nearest point ([#2537](https://github.com/andymai/brepkit/issues/2537)) ([840ddce](https://github.com/andymai/brepkit/commit/840ddceba1d17935e4f64b7769bdc7c3413eca2f)), closes [#2470](https://github.com/andymai/brepkit/issues/2470)

## [4.11.26](https://github.com/andymai/brepkit/compare/v4.11.25...v4.11.26) (2026-11-16)


### Bug Fixes

* **algo:** fuse a post between two rails and balls across a flat ring exactly ([#2549](https://github.com/andymai/brepkit/issues/2549)) ([63ab2cb](https://github.com/andymai/brepkit/commit/63ab2cb2d20521d16770c8b172e34a7a33830418))
* **algo:** keep a coplanar piece unless a section has its two ends ([#2508](https://github.com/andymai/brepkit/issues/2508)) ([7295743](https://github.com/andymai/brepkit/commit/7295743f417082ad453356a34fc38a55759605eb))
* **algo:** read a section's windows against the face's true arcs ([#2539](https://github.com/andymai/brepkit/issues/2539)) ([0ff2279](https://github.com/andymai/brepkit/commit/0ff2279d5c0c17a70a5e637d02e39ba0e18b3591))
* **algo:** read an edge crossing between sample points out of one plane ([#2530](https://github.com/andymai/brepkit/issues/2530)) ([fa3f76b](https://github.com/andymai/brepkit/commit/fa3f76b1502845b56843bfabe85037bfb1c13d71))
* **algo:** split a curve that shares its ends with another path before assembly ([#2536](https://github.com/andymai/brepkit/issues/2536)) ([bc18daa](https://github.com/andymai/brepkit/commit/bc18daac3c19f332843319cbbc968dc265e21bc9))
* **blend:** hold a B-spline corner edge's bow in a round's notch check ([#2542](https://github.com/andymai/brepkit/issues/2542)) ([30b10f4](https://github.com/andymai/brepkit/commit/30b10f47609bb0cf1eaa03e3809390eec392a19a))
* **blend:** round a plane and a cylinder along the axis with a cylinder ([#2518](https://github.com/andymai/brepkit/issues/2518)) ([b0b9f03](https://github.com/andymai/brepkit/commit/b0b9f03c76d014c7b5883910845de760ac3eeb91))
* **check:** read a curved face's holes in its surface's parameters ([#2532](https://github.com/andymai/brepkit/issues/2532)) ([f1d7eae](https://github.com/andymai/brepkit/commit/f1d7eaedbf3a794444bed71cbffe88bc1843328d))
* **check:** report two flat faces of one solid that cover the same area ([#2512](https://github.com/andymai/brepkit/issues/2512)) ([3408aad](https://github.com/andymai/brepkit/commit/3408aad5a42c90b5806ea4f96dd91ae8f5699d3e))
* **io:** split bodies at shared edges and find crossings in a mesh import ([#2505](https://github.com/andymai/brepkit/issues/2505)) ([59ff8e4](https://github.com/andymai/brepkit/commit/59ff8e4b21859dd81e0444624294c17eb041593d))
* **math:** march a section to the edge of its patches ([#2540](https://github.com/andymai/brepkit/issues/2540)) ([a2171c7](https://github.com/andymai/brepkit/commit/a2171c7fa436d00b192f932af76a1d5f8645ec59))
* **math:** split a surface of degree zero, or not clamped, into its exact patches ([#2506](https://github.com/andymai/brepkit/issues/2506)) ([7c4f3a1](https://github.com/andymai/brepkit/commit/7c4f3a184b7baf8e18f03cd774a5e6e9d3f683bd))
* **operations:** chamfer chains turn corners and run along a cylinder's rulings ([#2538](https://github.com/andymai/brepkit/issues/2538)) ([a2b275f](https://github.com/andymai/brepkit/commit/a2b275f00ecc3c5a6ed084c8d99f1a80fd74a271))
* **operations:** mesh a wall whose rim runs round a notch ([#2504](https://github.com/andymai/brepkit/issues/2504)) ([bc78568](https://github.com/andymai/brepkit/commit/bc78568249ccdde3466356f8342fd78d935ac647))
* **operations:** refuse a blend or faired surface that folds ([#2528](https://github.com/andymai/brepkit/issues/2528)) ([256ed7d](https://github.com/andymai/brepkit/commit/256ed7d189ea67f3cc742e3a8e64810274238177))
* **operations:** revolve the other way for a negative angle ([#2546](https://github.com/andymai/brepkit/issues/2546)) ([0e3d2ba](https://github.com/andymai/brepkit/commit/0e3d2ba612e543143d7490d7955868b164c71e06))
* **tessellate:** close spline faces whose chords do not hold in (u, v) ([#2478](https://github.com/andymai/brepkit/issues/2478)) ([a82cc2b](https://github.com/andymai/brepkit/commit/a82cc2b497fd21f59f60a43d733f5c3647e7a328))


### Performance

* **blend:** refuse two chamfers at one corner before the other trims ([#2534](https://github.com/andymai/brepkit/issues/2534)) ([56205dd](https://github.com/andymai/brepkit/commit/56205ddf2e638847d5f95788f71b0c3c8e9ef008))
* **boolean:** the slowest booleans' ray casting, trims, touch gate, boxes, hole polygons and section seeds ([#2496](https://github.com/andymai/brepkit/issues/2496)) ([be7eb09](https://github.com/andymai/brepkit/commit/be7eb0952269cbdf085548dd2b5d0e2965ef8bf3))
* **check:** integrate round a surface of revolution in closed form ([#2516](https://github.com/andymai/brepkit/issues/2516)) ([ee5764f](https://github.com/andymai/brepkit/commit/ee5764f817521b5bdaa23dbfb0a41ac5d3b160e5))
* **topology:** a checkpoint and an IGES export cost what they touch ([#2533](https://github.com/andymai/brepkit/issues/2533)) ([f65f0c7](https://github.com/andymai/brepkit/commit/f65f0c7c283295586f8871254dfb5f5bea66bee2))

## [4.11.25](https://github.com/andymai/brepkit/compare/v4.11.24...v4.11.25) (2026-11-15)


### Bug Fixes

* **algo:** read a ball's loop past a pole round its own side ([#2499](https://github.com/andymai/brepkit/issues/2499)) ([a2b789c](https://github.com/andymai/brepkit/commit/a2b789c4e2f5eef42ce2913ac4e9b904990b6b46))
* **wasm:** round and bevel past an edge that lies inside one surface ([#2491](https://github.com/andymai/brepkit/issues/2491)) ([9bd5edb](https://github.com/andymai/brepkit/commit/9bd5edb00d96eda31f8e117e9e631cba89f7e991))

## [4.11.24](https://github.com/andymai/brepkit/compare/v4.11.23...v4.11.24) (2026-11-15)


### Bug Fixes

* **blend:** notch an end wall whose corner edge is an arc ([#2467](https://github.com/andymai/brepkit/issues/2467)) ([5c11689](https://github.com/andymai/brepkit/commit/5c11689c6970ead92df00035ccd19148b34d4bfb))

## [4.11.23](https://github.com/andymai/brepkit/compare/v4.11.22...v4.11.23) (2026-11-15)


### Bug Fixes

* **operations:** mesh a spline face that bends back on its own surface ([#2471](https://github.com/andymai/brepkit/issues/2471)) ([b14ae65](https://github.com/andymai/brepkit/commit/b14ae6559bdf3cebb41be9b529dbdaf037cb4914))

## [4.11.22](https://github.com/andymai/brepkit/compare/v4.11.21...v4.11.22) (2026-11-15)


### Bug Fixes

* **wasm:** leave a wall's seam out of a chamfer pick ([#2484](https://github.com/andymai/brepkit/issues/2484)) ([aa81177](https://github.com/andymai/brepkit/commit/aa8117781a4ef89af858102be15f635b90f2684a))

## [4.11.21](https://github.com/andymai/brepkit/compare/v4.11.20...v4.11.21) (2026-11-15)


### Bug Fixes

* **algo:** classify a wall with a saddle hole that no section cuts ([#2480](https://github.com/andymai/brepkit/issues/2480)) ([a3505ba](https://github.com/andymai/brepkit/commit/a3505ba1cdd5891fcad96c691c310e3f5f3e4859))
* **algo:** end a section at the vertex where two spline edges meet ([#2461](https://github.com/andymai/brepkit/issues/2461)) ([026bee5](https://github.com/andymai/brepkit/commit/026bee50f9c01da9457bc3b34a2f50745ead0234))
* **algo:** keep a wall's arcs on a whole torus ring ([#2483](https://github.com/andymai/brepkit/issues/2483)) ([309dc70](https://github.com/andymai/brepkit/commit/309dc7028e71605fc7a718c498f175dbeb190318))
* **algo:** split a ring's cap where a spoke from the bore ends in it ([#2481](https://github.com/andymai/brepkit/issues/2481)) ([7ea8e30](https://github.com/andymai/brepkit/commit/7ea8e30ee4ad2837aa9959116acb905d21d55ddd))
* **algo:** split an opening's rim where a curved section ends on it ([#2482](https://github.com/andymai/brepkit/issues/2482)) ([df619c3](https://github.com/andymai/brepkit/commit/df619c3eba993aeb7a5097f2d1c8b021016a9141))

## [4.11.20](https://github.com/andymai/brepkit/compare/v4.11.19...v4.11.20) (2026-11-15)


### Performance

* **blend:** a fillet and a chamfer cost the same among other shapes ([#2454](https://github.com/andymai/brepkit/issues/2454)) ([9c6f53f](https://github.com/andymai/brepkit/commit/9c6f53f0fbbdc30c46ffa8d4e4b5e1ac1cd17931))

## [4.11.19](https://github.com/andymai/brepkit/compare/v4.11.18...v4.11.19) (2026-11-15)


### Bug Fixes

* **operations:** weld a hole's walls facing into the hole ([#2473](https://github.com/andymai/brepkit/issues/2473)) ([cc2dead](https://github.com/andymai/brepkit/commit/cc2dead1d053977e9f756fc60befc4af9abee093))

## [4.11.18](https://github.com/andymai/brepkit/compare/v4.11.17...v4.11.18) (2026-11-15)


### Bug Fixes

* **algo:** edges on one curve do not cross at their sample points ([#2462](https://github.com/andymai/brepkit/issues/2462)) ([43dc136](https://github.com/andymai/brepkit/commit/43dc136d6503bb05a298fed55d2fbef18dfb6d10))
* **algo:** split a ring by faces through its axis ([#2466](https://github.com/andymai/brepkit/issues/2466)) ([333663a](https://github.com/andymai/brepkit/commit/333663a71fa46d34a344e8f8c009ae106e10f724))
* **check:** report a face whose hole crosses its outline ([#2452](https://github.com/andymai/brepkit/issues/2452)) ([06d64b3](https://github.com/andymai/brepkit/commit/06d64b37035e11b2269bf1906eb70e82437c91f5)), closes [#2444](https://github.com/andymai/brepkit/issues/2444)
* **io:** join the triangles of an imported mesh at their edges ([#2448](https://github.com/andymai/brepkit/issues/2448)) ([c8b7eb1](https://github.com/andymai/brepkit/commit/c8b7eb138f710955f32c9e6ece1ee9d6e2e8bb0d))
* **operations:** scale a solid by a small uniform factor ([#2447](https://github.com/andymai/brepkit/issues/2447)) ([8a37205](https://github.com/andymai/brepkit/commit/8a3720562f30eaf456c10170b8daab7dbd06f9ad))

## [4.11.17](https://github.com/andymai/brepkit/compare/v4.11.16...v4.11.17) (2026-11-14)


### Bug Fixes

* **algo:** edges that run along each other do not cross ([#2438](https://github.com/andymai/brepkit/issues/2438)) ([6a4783f](https://github.com/andymai/brepkit/commit/6a4783fd8609d7d7307c5258b4a1d10de0690475))
* **blend:** round along a face whose edges stand off its surface ([#2440](https://github.com/andymai/brepkit/issues/2440)) ([25e8f47](https://github.com/andymai/brepkit/commit/25e8f4787f6f7c026d8c3ceeebce327ed29f5a46))
* **operations:** round over a through-bore, then cut the bore back ([#2442](https://github.com/andymai/brepkit/issues/2442)) ([d360d50](https://github.com/andymai/brepkit/commit/d360d501e3f01c7e617e9f1062d87e8b17875ac8))

## [4.11.16](https://github.com/andymai/brepkit/compare/v4.11.15...v4.11.16) (2026-11-14)


### Bug Fixes

* **algo:** split a round's torus band at a coaxial circle ([#2439](https://github.com/andymai/brepkit/issues/2439)) ([eb5697e](https://github.com/andymai/brepkit/commit/eb5697e1e9494a1ebf6c4988d50a4523f9d78528))


### Performance

* B-spline surface pairs' sections kept, seeds and edge-face checks in parallel ([#2437](https://github.com/andymai/brepkit/issues/2437)) ([37dadc9](https://github.com/andymai/brepkit/commit/37dadc9480c477e36f757028ed324a02537d7e53))

## [4.11.15](https://github.com/andymai/brepkit/compare/v4.11.14...v4.11.15) (2026-11-14)


### Bug Fixes

* **math:** split a constraint at a lone vertex lying on it ([#2436](https://github.com/andymai/brepkit/issues/2436)) ([daa4ace](https://github.com/andymai/brepkit/commit/daa4ace6ce9afecb44f698b32fc4e3b41aa0da9b))


### Performance

* **check:** a B-spline face's sides along its spline add nothing to its volume ([#2434](https://github.com/andymai/brepkit/issues/2434)) ([1a52276](https://github.com/andymai/brepkit/commit/1a522765852cdffb7aed13c9e1db884daa86637d))

## [4.11.14](https://github.com/andymai/brepkit/compare/v4.11.13...v4.11.14) (2026-11-13)


### Performance

* **tessellate:** a spline edge or face is divided where it turns ([#2428](https://github.com/andymai/brepkit/issues/2428)) ([47692ff](https://github.com/andymai/brepkit/commit/47692ff307d35b1a74576dbdfe5eb9f8fb675d9c))

## [4.11.13](https://github.com/andymai/brepkit/compare/v4.11.12...v4.11.13) (2026-11-13)


### Performance

* **blend:** multiply then add in two steps in the new chamfer code ([#2421](https://github.com/andymai/brepkit/issues/2421)) ([f9d453e](https://github.com/andymai/brepkit/commit/f9d453e965b66964693ac36beb46fd5fd5edbe66))

## [4.11.12](https://github.com/andymai/brepkit/compare/v4.11.11...v4.11.12) (2026-11-13)


### Performance

* **math:** a B-spline surface or curve keeps what it has worked out ([#2418](https://github.com/andymai/brepkit/issues/2418)) ([4b250e5](https://github.com/andymai/brepkit/commit/4b250e557bf2ed7994f73460c14eb3385197d5ac))

## [4.11.11](https://github.com/andymai/brepkit/compare/v4.11.10...v4.11.11) (2026-11-13)


### Performance

* faster boolean steps on B-spline geometry ([#2417](https://github.com/andymai/brepkit/issues/2417)) ([13142ac](https://github.com/andymai/brepkit/commit/13142acdb6aa5c1db8148416806cee46b20e0211))

## [4.11.10](https://github.com/andymai/brepkit/compare/v4.11.9...v4.11.10) (2026-11-13)


### Bug Fixes

* **blend:** a chamfer ending at a face's inside corner trims back to the corner ([#2381](https://github.com/andymai/brepkit/issues/2381)) ([0eafbb9](https://github.com/andymai/brepkit/commit/0eafbb9dab9911f39cc1c7c8eede96b03a43e679))
* **blend:** a chamfer reaching exactly across a face takes its far edge ([#2416](https://github.com/andymai/brepkit/issues/2416)) ([1b9bd63](https://github.com/andymai/brepkit/commit/1b9bd63c8e9dab702011bafdb7042cd2f0f0c530))
* **blend:** a flat chamfer runs its contacts to a slanted end face's plane ([#2382](https://github.com/andymai/brepkit/issues/2382)) ([187b122](https://github.com/andymai/brepkit/commit/187b12240215ded92f86441fde068d3fa15aefb7))
* **blend:** split a face pinched along a contact over its own edge ([#2373](https://github.com/andymai/brepkit/issues/2373)) ([a350cdb](https://github.com/andymai/brepkit/commit/a350cdb7d18f9b65f585c855db9eaeb721f18ddd))
* **operations:** a two-distance chamfer the blend engine refuses rebuilds planes with flat bevels ([#2384](https://github.com/andymai/brepkit/issues/2384)) ([70f7982](https://github.com/andymai/brepkit/commit/70f7982e93e0eeb24354d13d6ba4e6cc93c90c41))
* **operations:** chamfer a body with curved edges through the blend engine ([#2379](https://github.com/andymai/brepkit/issues/2379)) ([66e2b61](https://github.com/andymai/brepkit/commit/66e2b616016d2ef62fa50c1354d9cd0c08274c68))
* **operations:** chamfer a rim whose wall or cap goes whole ([#2380](https://github.com/andymai/brepkit/issues/2380)) ([1183628](https://github.com/andymai/brepkit/commit/11836285487e5c2f02fc55ab42b5754c5b4b996b))
* **operations:** refuse a chamfer distance no face can hold ([#2378](https://github.com/andymai/brepkit/issues/2378)) ([88c1cd7](https://github.com/andymai/brepkit/commit/88c1cd7617700aa5dee5bf7bff35bd349861e6cc))


### Performance

* faster B-spline evaluation, derivatives and exact volume ([#2414](https://github.com/andymai/brepkit/issues/2414)) ([9ea56d9](https://github.com/andymai/brepkit/commit/9ea56d9fe5dac919c790d78394c070893db8f201))
* **math:** multiply then add in two steps, with no call to a software fma ([a34c384](https://github.com/andymai/brepkit/commit/a34c38483258dc81862ee6f634cbf0cf91ee8071))

## [4.11.9](https://github.com/andymai/brepkit/compare/v4.11.8...v4.11.9) (2026-11-13)


### Performance

* **algo:** cut a revolved spline solid through its axis without a fit or a search per sample ([#2408](https://github.com/andymai/brepkit/issues/2408)) ([206ec36](https://github.com/andymai/brepkit/commit/206ec368098e160eec6eb6cbc7f9049547d5d69c))

## [4.11.8](https://github.com/andymai/brepkit/compare/v4.11.7...v4.11.8) (2026-11-13)


### Bug Fixes

* **algo:** split a plane face along a NURBS face's edge that lies in it ([#2402](https://github.com/andymai/brepkit/issues/2402)) ([87d3e44](https://github.com/andymai/brepkit/commit/87d3e445a9576e7d28980906b3853289b52d9a55))

## [4.11.7](https://github.com/andymai/brepkit/compare/v4.11.6...v4.11.7) (2026-11-13)


### Performance

* **operations:** cut a NURBS tool out of a NURBS blank it lies inside without a section search ([#2403](https://github.com/andymai/brepkit/issues/2403)) ([0a14545](https://github.com/andymai/brepkit/commit/0a1454523e43794d76f269ee05957d0118783933))

## [4.11.6](https://github.com/andymai/brepkit/compare/v4.11.5...v4.11.6) (2026-11-13)


### Bug Fixes

* **operations:** loft profiles with spline edges along their curves ([#2399](https://github.com/andymai/brepkit/issues/2399)) ([3de6c91](https://github.com/andymai/brepkit/commit/3de6c917db754d8ea514bdc57914ae8c7cdfc60d))

## [4.11.5](https://github.com/andymai/brepkit/compare/v4.11.4...v4.11.5) (2026-11-12)


### Bug Fixes

* **io:** count the global section's lines in the IGES terminate line ([#2368](https://github.com/andymai/brepkit/issues/2368)) ([0bdefe7](https://github.com/andymai/brepkit/commit/0bdefe795edb9946709cd86722123d69cd64a025))

## [4.11.4](https://github.com/andymai/brepkit/compare/v4.11.3...v4.11.4) (2026-11-12)


### Bug Fixes

* **render:** find offscreen adapters once per process ([#2366](https://github.com/andymai/brepkit/issues/2366)) ([69c9f8a](https://github.com/andymai/brepkit/commit/69c9f8a9aa151517c85c79b537d656998e16e96f))

## [4.11.3](https://github.com/andymai/brepkit/compare/v4.11.2...v4.11.3) (2026-11-11)


### Bug Fixes

* **blend:** let a round end on a curved wall with an opening behind it ([#2364](https://github.com/andymai/brepkit/issues/2364)) ([7943354](https://github.com/andymai/brepkit/commit/794335439ea1a03d2e269278798f862464635f0f))

## [4.11.2](https://github.com/andymai/brepkit/compare/v4.11.1...v4.11.2) (2026-11-10)


### Bug Fixes

* **algo:** keep a chord across a round hole apart from the hole's arc ([#2361](https://github.com/andymai/brepkit/issues/2361)) ([e51b193](https://github.com/andymai/brepkit/commit/e51b19310b6b2fdb2b96a6f1b2820fb43e3c77cb))

## [4.11.1](https://github.com/andymai/brepkit/compare/v4.11.0...v4.11.1) (2026-11-09)


### Bug Fixes

* **topology:** let a seamed seed set the face-normal convention ([#2359](https://github.com/andymai/brepkit/issues/2359)) ([c30667e](https://github.com/andymai/brepkit/commit/c30667e85ac71b6eca3ec9791cece37e45b20e80))

## [4.11.0](https://github.com/andymai/brepkit/compare/v4.10.0...v4.11.0) (2026-11-09)


### Features

* **operations:** loft along guide rails and under end conditions ([#2331](https://github.com/andymai/brepkit/issues/2331)) ([b79c36e](https://github.com/andymai/brepkit/commit/b79c36e39ec07cf26db886305646f4b6f69dff46))


### Bug Fixes

* **blend:** land five contributor fillet PRs with a regular-point B-spline winding and certified sliver edges ([#2355](https://github.com/andymai/brepkit/issues/2355)) ([09dfef8](https://github.com/andymai/brepkit/commit/09dfef8ff6d657cd557838c9cb4119bc9dbbddc0))
* **blend:** land four contributor fillet PRs with exact mitre and capped-corner curves and a scale-free hole guard ([#2354](https://github.com/andymai/brepkit/issues/2354)) ([092099b](https://github.com/andymai/brepkit/commit/092099bd8bdcc16b55bba9f2531a925feaf42579))

## [4.10.0](https://github.com/andymai/brepkit/compare/v4.9.0...v4.10.0) (2026-11-09)


### Features

* **operations:** bridge edge chains with a blend surface, and match and fair surfaces ([#2334](https://github.com/andymai/brepkit/issues/2334)) ([88ac749](https://github.com/andymai/brepkit/commit/88ac749bc7a75c708ac965701eab0f0cd6e07c1f))
* **operations:** set a fillet's corner back along its rounds ([#2329](https://github.com/andymai/brepkit/issues/2329)) ([be8b891](https://github.com/andymai/brepkit/commit/be8b891a4cbbbf92d48b08961185ae854f7d64ff))


### Bug Fixes

* **blend:** land five contributor fillet PRs and refuse a curved cap's notch that crosses its boundary ([#2356](https://github.com/andymai/brepkit/issues/2356)) ([4d60291](https://github.com/andymai/brepkit/commit/4d60291b52b54bdbb4aa3375b74c2e70d44500d6))
* **operations:** mesh a NURBS face along its crease ([#2332](https://github.com/andymai/brepkit/issues/2332)) ([77f24a6](https://github.com/andymai/brepkit/commit/77f24a6579d5e050f33185571647e0c25648e272))
* **operations:** read touching pieces whose gap narrows to an edge ([#2338](https://github.com/andymai/brepkit/issues/2338)) ([47a2c6e](https://github.com/andymai/brepkit/commit/47a2c6e8ce1dbf63e12f14c18ad6578786a08e87))
* **tessellate:** walk every pointed cone's wall from its seam ([#2350](https://github.com/andymai/brepkit/issues/2350)) ([a244d6a](https://github.com/andymai/brepkit/commit/a244d6a44248ece1bbce2cced24053539203d69f))

## [4.9.0](https://github.com/andymai/brepkit/compare/v4.8.0...v4.9.0) (2026-11-07)


### Features

* **operations:** imprint faces and edges on a solid, and split it by faces ([#2325](https://github.com/andymai/brepkit/issues/2325)) ([6c30fd7](https://github.com/andymai/brepkit/commit/6c30fd7166e88c8fa31f1c795bcd47f6ffe0a2b7))


### Bug Fixes

* **blend:** roll a ball in a pocket's inner corner ([#2330](https://github.com/andymai/brepkit/issues/2330)) ([81057e9](https://github.com/andymai/brepkit/commit/81057e93908b5d833fb9463aa474693ecb39c0c5))

## [4.8.0](https://github.com/andymai/brepkit/compare/v4.7.1...v4.8.0) (2026-11-07)


### Features

* **operations:** take a horn torus, its radii equal, as a primitive ([#2324](https://github.com/andymai/brepkit/issues/2324)) ([5638fe0](https://github.com/andymai/brepkit/commit/5638fe03d1c92057ebe8e75a4360366bfe234fb6))


### Bug Fixes

* **blend:** keep a rebuilt fillet shell facing out wherever the part sits ([#2327](https://github.com/andymai/brepkit/issues/2327)) ([7ddebe4](https://github.com/andymai/brepkit/commit/7ddebe420889428d24403ad740abcf71b3e4e091))

## [4.7.1](https://github.com/andymai/brepkit/compare/v4.7.0...v4.7.1) (2026-11-07)


### Bug Fixes

* **operations:** extrude a circle off its normal to an oblique wall ([#2320](https://github.com/andymai/brepkit/issues/2320)) ([69952a7](https://github.com/andymai/brepkit/commit/69952a72fb9aa2d8ff4727e2a1a7e6f3e34dfe95))

## [4.7.0](https://github.com/andymai/brepkit/compare/v4.6.30...v4.7.0) (2026-11-07)


### Features

* **operations:** build open shells from open wires ([#2317](https://github.com/andymai/brepkit/issues/2317)) ([9acb394](https://github.com/andymai/brepkit/commit/9acb39466160b886abfa077f8a6fe779a2ae9644))


### Bug Fixes

* **algo:** split a whole torus into bands at loops winding its ring ([#2305](https://github.com/andymai/brepkit/issues/2305)) ([c1ad960](https://github.com/andymai/brepkit/commit/c1ad96073e4de041d13d91cb746ac096e4a3b7bd))
* **algo:** stop a cut from filling holes in a face it splits ([#2314](https://github.com/andymai/brepkit/issues/2314)) ([8132935](https://github.com/andymai/brepkit/commit/81329354d4ffda949c49b10e4abf1f32f13c30a1))
* **algo:** stop a flat cut welding a curved wall's arc to a chord ([#2319](https://github.com/andymai/brepkit/issues/2319)) ([39e32c2](https://github.com/andymai/brepkit/commit/39e32c25d77698596a6733b36aeeabab725cccd2))
* **algo:** stop the classifier missing a whole torus inside a larger solid ([#2315](https://github.com/andymai/brepkit/issues/2315)) ([a062651](https://github.com/andymai/brepkit/commit/a062651a1783682946988096df7d05bf19d6e12d))
* **blend:** roll a true ball so a saddle fillet stays tangent ([#2321](https://github.com/andymai/brepkit/issues/2321)) ([2645722](https://github.com/andymai/brepkit/commit/2645722261d8198624cb53acddcdffe6e5e4652c)), closes [#2161](https://github.com/andymai/brepkit/issues/2161)
* **operations:** follow a sweep's path chain whichever way its edges are stored ([#2323](https://github.com/andymai/brepkit/issues/2323)) ([80c980b](https://github.com/andymai/brepkit/commit/80c980b5c4512d452e59af16657229d323eae282))

## [4.6.30](https://github.com/andymai/brepkit/compare/v4.6.29...v4.6.30) (2026-11-07)


### Bug Fixes

* **heal:** merge a sphere's two halves into one face when simplifying ([#2311](https://github.com/andymai/brepkit/issues/2311)) ([c4d72e5](https://github.com/andymai/brepkit/commit/c4d72e5245452aac53dfa8279d1715a5754ded74))

## [4.6.29](https://github.com/andymai/brepkit/compare/v4.6.28...v4.6.29) (2026-11-07)


### Bug Fixes

* **blend:** run a straight round's ends on to tilted end faces ([#2309](https://github.com/andymai/brepkit/issues/2309)) ([0ffc2a1](https://github.com/andymai/brepkit/commit/0ffc2a13d497414cffb7284401b1cfde5935ccab))
* **operations:** round an edge that ends at a concave corner ([#2313](https://github.com/andymai/brepkit/issues/2313)) ([0dd2f42](https://github.com/andymai/brepkit/commit/0dd2f426af1572d6cddf28cc0506bba81967c345))

## [4.6.28](https://github.com/andymai/brepkit/compare/v4.6.27...v4.6.28) (2026-11-07)


### Bug Fixes

* **blend:** fillet a closed rim between a flat face and a B-spline wall ([#2310](https://github.com/andymai/brepkit/issues/2310)) ([41b7be5](https://github.com/andymai/brepkit/commit/41b7be5e6291adfe33a340cb4fcd6f806757d928))
* **io:** write IGES faces as trimmed surfaces and sew them back into solids ([#2293](https://github.com/andymai/brepkit/issues/2293)) ([78b8956](https://github.com/andymai/brepkit/commit/78b895652f752d9fa127632ce9e4e7fc7894237a))
* **operations:** build a revolve one face per profile edge, and sweep holes as passages ([#2292](https://github.com/andymai/brepkit/issues/2292)) ([75bdc26](https://github.com/andymai/brepkit/commit/75bdc2651ea6c8112abb76683d627a307bc689d7))
* **operations:** chamfer tangent chains of lines and arcs exactly ([#2291](https://github.com/andymai/brepkit/issues/2291)) ([4b0dbc5](https://github.com/andymai/brepkit/commit/4b0dbc5ef24c2bc3001555977b33ed6ad58f2811))
* **operations:** draft a cylinder wall along the pull into a cone ([#2308](https://github.com/andymai/brepkit/issues/2308)) ([c7eda33](https://github.com/andymai/brepkit/commit/c7eda33bdb82d73a600860f80d93f685b1af4b10))
* **operations:** refuse touching pieces pressed together across a face ([#2307](https://github.com/andymai/brepkit/issues/2307)) ([3d8b02f](https://github.com/andymai/brepkit/commit/3d8b02fd45dca653db2782e6da9d09933ca9dc36))

## [4.6.27](https://github.com/andymai/brepkit/compare/v4.6.26...v4.6.27) (2026-11-07)


### Bug Fixes

* **blend:** a cap notch splits a B-spline rim ([#2303](https://github.com/andymai/brepkit/issues/2303)) ([601c65c](https://github.com/andymai/brepkit/commit/601c65cbb840add70bb678556aef8824b2d828f2))
* **blend:** a closed fillet band's seam is its round's arc, not a chord ([#2296](https://github.com/andymai/brepkit/issues/2296)) ([3a00729](https://github.com/andymai/brepkit/commit/3a007296303557da5d24f22a2ba064dc1bc59dbd))
* **blend:** a radius at a mitre's limit to a file's digits builds ([#2304](https://github.com/andymai/brepkit/issues/2304)) ([c314845](https://github.com/andymai/brepkit/commit/c314845b6ea6b8f1cacc963086ebf3ccb76d2b55))
* **blend:** mitre square corners read from files; one section where fillets run on round ([#2298](https://github.com/andymai/brepkit/issues/2298)) ([869ea38](https://github.com/andymai/brepkit/commit/869ea38075617d61388e0d1c765883be272cbed3))
* **blend:** one vertex for contact ends a file's kink apart ([#2302](https://github.com/andymai/brepkit/issues/2302)) ([8e270ea](https://github.com/andymai/brepkit/commit/8e270ea3377c642f8b789944a01c76b141c3d8ac))
* **blend:** refuse a closed contact on a plane face that a hole crosses ([#2297](https://github.com/andymai/brepkit/issues/2297)) ([6ba576f](https://github.com/andymai/brepkit/commit/6ba576fd924d629afbc46bf34dfdf5326d1a259f))
* **blend:** set back trihedral corners whose stripes differ in length ([#2301](https://github.com/andymai/brepkit/issues/2301)) ([ab645b5](https://github.com/andymai/brepkit/commit/ab645b51c5a54923f439978e21e2c2d5edcc29b6))
* **operations:** fuse solids that only touch into separate pieces ([#2289](https://github.com/andymai/brepkit/issues/2289)) ([158db58](https://github.com/andymai/brepkit/commit/158db58b62fcbe1e4b4706766abc9449a958d0ce))
* **topology:** with no seed, a shell's faces vote on its boundary-walk convention ([#2299](https://github.com/andymai/brepkit/issues/2299)) ([adbee8d](https://github.com/andymai/brepkit/commit/adbee8db68755660eaebad21d4730735cecc0525))

## [4.6.26](https://github.com/andymai/brepkit/compare/v4.6.25...v4.6.26) (2026-11-03)


### Bug Fixes

* **operations:** keep a box across a torus's hole from reading as inside the torus ([#2287](https://github.com/andymai/brepkit/issues/2287)) ([f56bfef](https://github.com/andymai/brepkit/commit/f56bfeffd48ba2736d3d4bc28d9f271d5a8b569d))

## [4.6.25](https://github.com/andymai/brepkit/compare/v4.6.24...v4.6.25) (2026-11-03)


### Bug Fixes

* **algo:** split a whole circle on a torus or sphere from its seam ([#2284](https://github.com/andymai/brepkit/issues/2284)) ([92c4440](https://github.com/andymai/brepkit/commit/92c444039a1ef8ca87a5c790ebd3e2c9b5bd721b))

## [4.6.24](https://github.com/andymai/brepkit/compare/v4.6.23...v4.6.24) (2026-11-03)


### Bug Fixes

* **algo:** fuse two revolved half rings into the ring exactly ([#2281](https://github.com/andymai/brepkit/issues/2281)) ([64f8fd4](https://github.com/andymai/brepkit/commit/64f8fd426ef878be8b0d209aa684c1fee91e5d4e)), closes [#2183](https://github.com/andymai/brepkit/issues/2183)

## [4.6.23](https://github.com/andymai/brepkit/compare/v4.6.22...v4.6.23) (2026-11-03)


### Bug Fixes

* **algo:** read a partial revolution's torus band by its ring angle ([#2278](https://github.com/andymai/brepkit/issues/2278)) ([56fff99](https://github.com/andymai/brepkit/commit/56fff99888f3888778dac9a3f64abd379b3a0495))

## [4.6.22](https://github.com/andymai/brepkit/compare/v4.6.21...v4.6.22) (2026-11-03)


### Bug Fixes

* **algo:** join coaxial walls and rings whose seams lie at different angles ([#2276](https://github.com/andymai/brepkit/issues/2276)) ([2ed19db](https://github.com/andymai/brepkit/commit/2ed19dbf993a4961f2a1c0de1c1aa15fe8e6ac49)), closes [#2193](https://github.com/andymai/brepkit/issues/2193)

## [4.6.21](https://github.com/andymai/brepkit/compare/v4.6.20...v4.6.21) (2026-11-03)


### Bug Fixes

* **algo:** give a loop winding a cylinder's axis no disc of its own ([#2275](https://github.com/andymai/brepkit/issues/2275)) ([d61b098](https://github.com/andymai/brepkit/commit/d61b098cd61254ffa67c89cd068401486373a40d))

## [4.6.20](https://github.com/andymai/brepkit/compare/v4.6.19...v4.6.20) (2026-11-01)


### Bug Fixes

* **algo:** cut a keyway whose outer face is tangent to the rod exactly ([#2272](https://github.com/andymai/brepkit/issues/2272)) ([2a921f3](https://github.com/andymai/brepkit/commit/2a921f3cee591d6ef179abd5f782b67d52d7d2cd)), closes [#2166](https://github.com/andymai/brepkit/issues/2166)

## [4.6.19](https://github.com/andymai/brepkit/compare/v4.6.18...v4.6.19) (2026-11-01)


### Bug Fixes

* **math:** cut a NURBS curve into Bezier pieces off each span's de Boor points ([#2267](https://github.com/andymai/brepkit/issues/2267)) ([8891714](https://github.com/andymai/brepkit/commit/889171415c959e206029a23f9c7c14b49e645b32))

## [4.6.18](https://github.com/andymai/brepkit/compare/v4.6.17...v4.6.18) (2026-11-01)


### Bug Fixes

* **algo:** lay a plane's internal line loop out in its boundary's frame ([#2269](https://github.com/andymai/brepkit/issues/2269)) ([39f8d2a](https://github.com/andymai/brepkit/commit/39f8d2a5d2e92bece591636e7ed3e333887f76d7))

## [4.6.17](https://github.com/andymai/brepkit/compare/v4.6.16...v4.6.17) (2026-11-01)


### Bug Fixes

* **operations:** sweep each profile edge on its own curve in sweep and helical_sweep ([#2266](https://github.com/andymai/brepkit/issues/2266)) ([ffb7181](https://github.com/andymai/brepkit/commit/ffb71813a3c3237eed207d39ef721ffb63ebcd45)), closes [#2170](https://github.com/andymai/brepkit/issues/2170)

## [4.6.16](https://github.com/andymai/brepkit/compare/v4.6.15...v4.6.16) (2026-11-01)


### Bug Fixes

* **check:** find a ray's crossings on a NURBS face patch by patch ([#2262](https://github.com/andymai/brepkit/issues/2262)) ([603752e](https://github.com/andymai/brepkit/commit/603752e3e099429901f545db949b930cc0f529b6))


### Performance

* **operations:** grow a twisted NURBS grid by what its worst cell needs ([#2264](https://github.com/andymai/brepkit/issues/2264)) ([d22bcd1](https://github.com/andymai/brepkit/commit/d22bcd1765b32b0a20cd3125c0cdcaf0de48f205))

## [4.6.15](https://github.com/andymai/brepkit/compare/v4.6.14...v4.6.15) (2026-10-31)


### Performance

* **check:** read a whole rational patch bounded by its own arcs over its domain ([#2261](https://github.com/andymai/brepkit/issues/2261)) ([e4f9079](https://github.com/andymai/brepkit/commit/e4f9079a914f2b1ac54152d9d1c1f3740ab519b1))

## [4.6.14](https://github.com/andymai/brepkit/compare/v4.6.13...v4.6.14) (2026-10-31)


### Bug Fixes

* **algo:** sample a notched section loop on a curved face inside itself ([#2254](https://github.com/andymai/brepkit/issues/2254)) ([8d30c17](https://github.com/andymai/brepkit/commit/8d30c175a5d3940cd39f8c63452ec5d6dca56843)), closes [#2190](https://github.com/andymai/brepkit/issues/2190)
* **operations:** sweep each profile edge on its own curve in sweep_with_options ([#2255](https://github.com/andymai/brepkit/issues/2255)) ([7ba7a35](https://github.com/andymai/brepkit/commit/7ba7a351c66c31f4ff1a0518711ad288cf7636b2)), closes [#2247](https://github.com/andymai/brepkit/issues/2247) [#2248](https://github.com/andymai/brepkit/issues/2248)


### Performance

* **check:** read a whole NURBS patch over its domain when its sides are its own curves ([#2256](https://github.com/andymai/brepkit/issues/2256)) ([9c3d510](https://github.com/andymai/brepkit/commit/9c3d510021d973e5b7d7e21268d3ddc926913df3))

## [4.6.13](https://github.com/andymai/brepkit/compare/v4.6.12...v4.6.13) (2026-10-31)


### Bug Fixes

* **algo:** send a section loop that crosses a face's hole to the general splitter ([#2253](https://github.com/andymai/brepkit/issues/2253)) ([cdfa846](https://github.com/andymai/brepkit/commit/cdfa846415ee293ee626f45f792d2f0f909c9ec4)), closes [#2187](https://github.com/andymai/brepkit/issues/2187)

## [4.6.12](https://github.com/andymai/brepkit/compare/v4.6.11...v4.6.12) (2026-10-31)


### Performance

* **check:** integrate a whole NURBS patch over its own domain ([#2251](https://github.com/andymai/brepkit/issues/2251)) ([1990088](https://github.com/andymai/brepkit/commit/1990088fca1493099b378e7f0226e81accacb66f))

## [4.6.11](https://github.com/andymai/brepkit/compare/v4.6.10...v4.6.11) (2026-10-31)


### Bug Fixes

* **algo:** cross a plane face's curved edges on the curves when trimming a NURBS section ([#2241](https://github.com/andymai/brepkit/issues/2241)) ([1d28a0a](https://github.com/andymai/brepkit/commit/1d28a0a736f74f386061b6e1f929ca641a714ca8))
* **operations:** mesh a twisted NURBS face to its twist ([#2245](https://github.com/andymai/brepkit/issues/2245)) ([438ca32](https://github.com/andymai/brepkit/commit/438ca323ac4e3c89f80c14ea832fc6ce2aea5c12))

## [4.6.10](https://github.com/andymai/brepkit/compare/v4.6.9...v4.6.10) (2026-10-30)


### Bug Fixes

* **algo:** lay a cylinder wall's closed rims out in one turn of u ([#2240](https://github.com/andymai/brepkit/issues/2240)) ([89247d9](https://github.com/andymai/brepkit/commit/89247d9ee50e7a64341718d100c1c72371c5efa8))

## [4.6.9](https://github.com/andymai/brepkit/compare/v4.6.8...v4.6.9) (2026-10-30)


### Bug Fixes

* **algo:** intersect a NURBS face with the part of a cylinder or cone it can reach ([#2243](https://github.com/andymai/brepkit/issues/2243)) ([f36b7c3](https://github.com/andymai/brepkit/commit/f36b7c32836030a182f82fb022d5bd781fa09512))
* **algo:** read a plane sub-face's interior point on its curves ([#2237](https://github.com/andymai/brepkit/issues/2237)) ([98a64a1](https://github.com/andymai/brepkit/commit/98a64a10289d1f8f038d3f8720b2a8eaa2ccf02f))
* **check:** integrate a ring torus face's volume exactly along its boundary ([#2228](https://github.com/andymai/brepkit/issues/2228)) ([934a5e7](https://github.com/andymai/brepkit/commit/934a5e7477ea4300aba83912b7d1904114f3ae5d))
* **operations:** face an extruded NURBS face's caps out of the solid ([#2239](https://github.com/andymai/brepkit/issues/2239)) ([842ca58](https://github.com/andymai/brepkit/commit/842ca589cc8bec55d92b6cc27098e03f27433f7b))
* **operations:** loft a profile to a point as a pyramid or cone ([#2234](https://github.com/andymai/brepkit/issues/2234)) ([159d849](https://github.com/andymai/brepkit/commit/159d849a9c04ccccd842575fb1e61690fa848fbc))
* **operations:** loft profiles of different edge counts by matching their angles ([#2230](https://github.com/andymai/brepkit/issues/2230)) ([f7a38f8](https://github.com/andymai/brepkit/commit/f7a38f81cd5c94d7a91c60399d47d4555368b436))
* **operations:** loft twisted sides as ruled patches, wound toward the next section ([#2238](https://github.com/andymai/brepkit/issues/2238)) ([df9cfcb](https://github.com/andymai/brepkit/commit/df9cfcb4ceb715d1697e28f46e44b1d001da95d0))
* **operations:** split a solid through the boolean engine ([#2210](https://github.com/andymai/brepkit/issues/2210)) ([66a88b0](https://github.com/andymai/brepkit/commit/66a88b0014e3f7563435ddbb5b1dea29667355e3))
* **operations:** sweep along a chain of curved edges by their own curves ([#2231](https://github.com/andymai/brepkit/issues/2231)) ([04393d9](https://github.com/andymai/brepkit/commit/04393d952f8b48d62f3b03eb7db256135eabeebd))
* **operations:** thicken a curved face into a wall of even thickness ([#2233](https://github.com/andymai/brepkit/issues/2233)) ([e3ff9f2](https://github.com/andymai/brepkit/commit/e3ff9f23b9459e613de056249ef2421879722968))
* **wasm:** fillet along a radius law through the walking engine first ([#2236](https://github.com/andymai/brepkit/issues/2236)) ([7ed9b67](https://github.com/andymai/brepkit/commit/7ed9b6780735711d0ad3a350c690d9e5da30c48f))
* **wasm:** refuse to make a solid from a shell that does not close ([#2242](https://github.com/andymai/brepkit/issues/2242)) ([cf81d39](https://github.com/andymai/brepkit/commit/cf81d39d038a8e78cea9c65e270d327286539288))

## [4.6.8](https://github.com/andymai/brepkit/compare/v4.6.7...v4.6.8) (2026-10-30)


### Bug Fixes

* **check:** integrate a NURBS face's volume exactly along its boundary ([#2227](https://github.com/andymai/brepkit/issues/2227)) ([9055cc3](https://github.com/andymai/brepkit/commit/9055cc33bda5e5492dcd0c0b109105be07e06fd3))

## [4.6.7](https://github.com/andymai/brepkit/compare/v4.6.6...v4.6.7) (2026-10-30)


### Bug Fixes

* **algo:** find and classify a NURBS face's bulge between its edges ([#2220](https://github.com/andymai/brepkit/issues/2220)) ([68ea6a7](https://github.com/andymai/brepkit/commit/68ea6a77bc100fc841630cacdf8bf4f3dccc14c1))
* **operations:** hide a projected edge wherever a solid lies on its line of sight ([#2223](https://github.com/andymai/brepkit/issues/2223)) ([bd7ee10](https://github.com/andymai/brepkit/commit/bd7ee1013629570de0976637d58bc0cfa2e269be))
* **operations:** sew faces keeping their curves, holes and sense ([#2217](https://github.com/andymai/brepkit/issues/2217)) ([b74efcb](https://github.com/andymai/brepkit/commit/b74efcbf15c8a92d61104d72b49caf1be73165b8))

## [4.6.6](https://github.com/andymai/brepkit/compare/v4.6.5...v4.6.6) (2026-10-30)


### Bug Fixes

* **wasm:** chamfer through the walking engine first, as fillet does ([#2209](https://github.com/andymai/brepkit/issues/2209)) ([f3066b2](https://github.com/andymai/brepkit/commit/f3066b281e9f17f0d56478a8035d699f1b57bb64))

## [4.6.5](https://github.com/andymai/brepkit/compare/v4.6.4...v4.6.5) (2026-10-30)


### Bug Fixes

* **algo:** bound a plane on a ball's equator by arcs, not chords ([#2225](https://github.com/andymai/brepkit/issues/2225)) ([3a2a366](https://github.com/andymai/brepkit/commit/3a2a366419cce88a6fa8c598b854add3dcf18edf))

## [4.6.4](https://github.com/andymai/brepkit/compare/v4.6.3...v4.6.4) (2026-10-30)


### Bug Fixes

* **topology:** refuse to face a wire whose edges do not close ([#2222](https://github.com/andymai/brepkit/issues/2222)) ([5bb5af6](https://github.com/andymai/brepkit/commit/5bb5af6239a1d0554f3a3594730955e8df975954))

## [4.6.3](https://github.com/andymai/brepkit/compare/v4.6.2...v4.6.3) (2026-10-30)


### Bug Fixes

* **operations:** leave a rim on each open face when shelling ([#2211](https://github.com/andymai/brepkit/issues/2211)) ([af556b6](https://github.com/andymai/brepkit/commit/af556b60f1aae91d0cabe263ca3ebb940de3d232))

## [4.6.2](https://github.com/andymai/brepkit/compare/v4.6.1...v4.6.2) (2026-10-30)


### Bug Fixes

* **operations:** fill a Coons patch from its curves whichever way they run ([#2216](https://github.com/andymai/brepkit/issues/2216)) ([32f73db](https://github.com/andymai/brepkit/commit/32f73db336b3ffe48c010729be0148d10a72697c))
* **wasm:** give each face of a grouped mesh its own vertices so creases shade sharp ([#2215](https://github.com/andymai/brepkit/issues/2215)) ([0fac49c](https://github.com/andymai/brepkit/commit/0fac49cfc2d15b62c43909383a834158553d0894))

## [4.6.1](https://github.com/andymai/brepkit/compare/v4.6.0...v4.6.1) (2026-10-30)


### Bug Fixes

* **operations:** weld a face two solids share after round-off in fuse_all ([#2214](https://github.com/andymai/brepkit/issues/2214)) ([1b97ed0](https://github.com/andymai/brepkit/commit/1b97ed0548f45492b9c822f4ca53103e4ed2bf96))

## [4.6.0](https://github.com/andymai/brepkit/compare/v4.5.11...v4.6.0) (2026-10-30)


### Features

* **operations:** split a solid holding separate pieces into one solid per piece ([#2203](https://github.com/andymai/brepkit/issues/2203)) ([f3302b5](https://github.com/andymai/brepkit/commit/f3302b536e7be5a72beec7d207915910bea56496))


### Bug Fixes

* **wasm:** give a reversed face's normal its outward direction ([#2207](https://github.com/andymai/brepkit/issues/2207)) ([5f212ce](https://github.com/andymai/brepkit/commit/5f212ce333a6cd311e0b0d3072963bd0a4194e2d))
* **wasm:** project a point onto an analytic face in closed form ([#2206](https://github.com/andymai/brepkit/issues/2206)) ([1ddd6a1](https://github.com/andymai/brepkit/commit/1ddd6a113a7c916b56bb672306b9b46cd9a90fe5))

## [4.5.11](https://github.com/andymai/brepkit/compare/v4.5.10...v4.5.11) (2026-10-30)


### Bug Fixes

* **operations:** revolve a ring into one torus per circle ([#2204](https://github.com/andymai/brepkit/issues/2204)) ([aa5565c](https://github.com/andymai/brepkit/commit/aa5565c901e9d2fccbe3e10cc2ce9d73c005f256))

## [4.5.10](https://github.com/andymai/brepkit/compare/v4.5.9...v4.5.10) (2026-10-30)


### Bug Fixes

* **math:** meet a ball off a torus's axis in the loops its closed form gives ([#2160](https://github.com/andymai/brepkit/issues/2160)) ([848285a](https://github.com/andymai/brepkit/commit/848285a4780f22dd6648ab779638da5d1165d616))
* **operations:** probe every edge of a tool before calling it contained ([#2202](https://github.com/andymai/brepkit/issues/2202)) ([e20f559](https://github.com/andymai/brepkit/commit/e20f5596a25a4e29e5ee6a832949b0610062102c))
* **wasm:** give an arc's curve parameters its own span ([#2205](https://github.com/andymai/brepkit/issues/2205)) ([3bbc5d9](https://github.com/andymai/brepkit/commit/3bbc5d9152f8609a3faf605def0ff3ae97add3d8))

## [4.5.9](https://github.com/andymai/brepkit/compare/v4.5.8...v4.5.9) (2026-10-29)


### Bug Fixes

* **blend:** roll rim fillets in the wedge their faces form ([#2155](https://github.com/andymai/brepkit/issues/2155)) ([c1e35a6](https://github.com/andymai/brepkit/commit/c1e35a6ae6bc8905f38852941e8562f841f5f2d8))
* **blend:** sweep an open arc's fillet the way the arc runs ([#2156](https://github.com/andymai/brepkit/issues/2156)) ([69c2f99](https://github.com/andymai/brepkit/commit/69c2f9918394624a41b4a869986040411cf2ded6))
* **math:** intersect a flat NURBS patch with another as its plane's section ([#2149](https://github.com/andymai/brepkit/issues/2149)) ([fa9f4b7](https://github.com/andymai/brepkit/commit/fa9f4b7839e3242dc165bcf8433331e11ddd9542))
* **math:** trace where a plane touches a NURBS surface along a curve ([#2148](https://github.com/andymai/brepkit/issues/2148)) ([4bfc29b](https://github.com/andymai/brepkit/commit/4bfc29bf721d591492603a0308c2059884017d26))

## [4.5.8](https://github.com/andymai/brepkit/compare/v4.5.7...v4.5.8) (2026-10-29)


### Bug Fixes

* **blend:** fillet rims and corners that end on a cap's hole ([#2151](https://github.com/andymai/brepkit/issues/2151)) ([dc2cb3b](https://github.com/andymai/brepkit/commit/dc2cb3b8d0c0465677cffdca7154d3f2c3575f28))

## [4.5.7](https://github.com/andymai/brepkit/compare/v4.5.6...v4.5.7) (2026-10-29)


### Bug Fixes

* **blend:** round a set-back trihedral corner on the ball's own sphere ([#2153](https://github.com/andymai/brepkit/issues/2153)) ([14dd3fd](https://github.com/andymai/brepkit/commit/14dd3fdf7c5cbf596a3a937bf5d3425303c8eb25))

## [4.5.6](https://github.com/andymai/brepkit/compare/v4.5.5...v4.5.6) (2026-10-29)


### Bug Fixes

* **math:** end a plane section's curves where the section crosses itself ([#2147](https://github.com/andymai/brepkit/issues/2147)) ([de389a9](https://github.com/andymai/brepkit/commit/de389a9db06fb0a73a87b9c2a089cf2429e1e49b))
* **wasm:** stop rejecting exact fillets on wide parts for chord error ([#2152](https://github.com/andymai/brepkit/issues/2152)) ([c009e40](https://github.com/andymai/brepkit/commit/c009e403ca816f58794b2bc98d144ec97062290b))

## [4.5.5](https://github.com/andymai/brepkit/compare/v4.5.4...v4.5.5) (2026-10-29)


### Bug Fixes

* **math:** meet cones sharing an apex along their shared rulings ([#2142](https://github.com/andymai/brepkit/issues/2142)) ([45a56c6](https://github.com/andymai/brepkit/commit/45a56c62fa86ed4f37df8b910b2cb23f33e5f5ae))

## [4.5.4](https://github.com/andymai/brepkit/compare/v4.5.3...v4.5.4) (2026-10-29)


### Bug Fixes

* **math:** meet a ball touching a ring torus off its axis at the touching point ([#2143](https://github.com/andymai/brepkit/issues/2143)) ([eab41c8](https://github.com/andymai/brepkit/commit/eab41c88cf35aa521be2494179bde3a2e7e0f1d3))
* **math:** read a plane section's nodes and extrema within rounding of the plane ([#2144](https://github.com/andymai/brepkit/issues/2144)) ([f527076](https://github.com/andymai/brepkit/commit/f5270761894f0da33283f05a8f9618eb69c901d1))

## [4.5.3](https://github.com/andymai/brepkit/compare/v4.5.2...v4.5.3) (2026-10-29)


### Bug Fixes

* **math:** meet equal cylinders whose axes cross in exact cornered loops ([#2141](https://github.com/andymai/brepkit/issues/2141)) ([141c51d](https://github.com/andymai/brepkit/commit/141c51d019eb3df1ae9438e5f309816b659398c2))

## [4.5.2](https://github.com/andymai/brepkit/compare/v4.5.1...v4.5.2) (2026-10-29)


### Bug Fixes

* **math:** find plane sections of NURBS surfaces smaller than a grid cell ([#2138](https://github.com/andymai/brepkit/issues/2138)) ([4e5f263](https://github.com/andymai/brepkit/commit/4e5f2631233625ae013d0d1583a0f2b3487b5529))

## [4.5.1](https://github.com/andymai/brepkit/compare/v4.5.0...v4.5.1) (2026-10-29)


### Bug Fixes

* **math:** meet touching coaxial tori and balls along their one circle ([#2132](https://github.com/andymai/brepkit/issues/2132)) ([3166ff9](https://github.com/andymai/brepkit/commit/3166ff936a53e4e9fde9e20ef075113fb172cfb8))

## [4.5.0](https://github.com/andymai/brepkit/compare/v4.4.3...v4.5.0) (2026-10-29)


### Features

* **math:** return a cone's parabola and hyperbola sections exactly ([#2135](https://github.com/andymai/brepkit/issues/2135)) ([40c5081](https://github.com/andymai/brepkit/commit/40c50811fc58b268399a00696484ae8bcb4cf432))


### Bug Fixes

* **algo:** intersect a sphere face with a NURBS face on the exact sphere ([#2136](https://github.com/andymai/brepkit/issues/2136)) ([52d3c4e](https://github.com/andymai/brepkit/commit/52d3c4e9135782f9cd2194c60fa818e65034a661))

## [4.4.3](https://github.com/andymai/brepkit/compare/v4.4.2...v4.4.3) (2026-10-29)


### Bug Fixes

* **math:** close plane sections of NURBS surfaces that loop ([#2133](https://github.com/andymai/brepkit/issues/2133)) ([1d83534](https://github.com/andymai/brepkit/commit/1d8353403d434ac8e6e63b15d03350d4e5036500))
* **math:** intersect parallel cylinders along exact rulings ([#2130](https://github.com/andymai/brepkit/issues/2130)) ([4c4a183](https://github.com/andymai/brepkit/commit/4c4a1835a266d1de9c20cef3a7acd0c86e3ff910))

## [4.4.2](https://github.com/andymai/brepkit/compare/v4.4.1...v4.4.2) (2026-10-29)


### Bug Fixes

* **math:** fit NURBS intersection curves to tolerance between their points ([#2127](https://github.com/andymai/brepkit/issues/2127)) ([68d09e6](https://github.com/andymai/brepkit/commit/68d09e68a546fa4ce3a4d18c557a48edffb4a361))

## [4.4.1](https://github.com/andymai/brepkit/compare/v4.4.0...v4.4.1) (2026-10-29)


### Bug Fixes

* **math:** return exact circles and ellipses from closed-form analytic sections ([#2128](https://github.com/andymai/brepkit/issues/2128)) ([b46fe4b](https://github.com/andymai/brepkit/commit/b46fe4b7a4fe42d7e3e3b128e767351832f168df))

## [4.4.0](https://github.com/andymai/brepkit/compare/v4.3.18...v4.4.0) (2026-10-28)


### Features

* **math:** return exact rulings, touch points and small circles from planes ([#2125](https://github.com/andymai/brepkit/issues/2125)) ([310e149](https://github.com/andymai/brepkit/commit/310e14925cf9629b269862042e5f6fb9c19f38b2))

## [4.3.18](https://github.com/andymai/brepkit/compare/v4.3.17...v4.3.18) (2026-10-28)


### Bug Fixes

* **operations:** bound trimmed sphere and torus faces exactly ([#2118](https://github.com/andymai/brepkit/issues/2118)) ([d4d631d](https://github.com/andymai/brepkit/commit/d4d631dc8e9b677256442fbfb56cf5a6b67eab5f))

## [4.3.17](https://github.com/andymai/brepkit/compare/v4.3.16...v4.3.17) (2026-10-28)


### Bug Fixes

* **operations:** accept a solid whose boundary touches itself at a point ([#2117](https://github.com/andymai/brepkit/issues/2117)) ([50a11c8](https://github.com/andymai/brepkit/commit/50a11c889655d942c559a4616f5a48c4c6fa55cc))

## [4.3.16](https://github.com/andymai/brepkit/compare/v4.3.15...v4.3.16) (2026-10-28)


### Bug Fixes

* **operations:** give a convex hull one face per facet ([#2120](https://github.com/andymai/brepkit/issues/2120)) ([8a0ac25](https://github.com/andymai/brepkit/commit/8a0ac2590c8be46ca50364ae95186326dfa42136))

## [4.3.15](https://github.com/andymai/brepkit/compare/v4.3.14...v4.3.15) (2026-10-28)


### Bug Fixes

* **operations:** revolve a circle part way whichever way its profile faces ([#2119](https://github.com/andymai/brepkit/issues/2119)) ([f0d52d0](https://github.com/andymai/brepkit/commit/f0d52d0d8d725eb3b97a6543b123d4796683ba4e))

## [4.3.14](https://github.com/andymai/brepkit/compare/v4.3.13...v4.3.14) (2026-10-28)


### Bug Fixes

* **algo:** section a torus through the node where a box face touches its tube's inner side ([#2115](https://github.com/andymai/brepkit/issues/2115)) ([3b15420](https://github.com/andymai/brepkit/commit/3b15420d4a2712959060fb2ac1987cd6846e0067))
* **algo:** split each rebuilt sphere seam arc at its middle ([#2113](https://github.com/andymai/brepkit/issues/2113)) ([84491f7](https://github.com/andymai/brepkit/commit/84491f7539f4437b3b231f6efff6c2024444518b))

## [4.3.13](https://github.com/andymai/brepkit/compare/v4.3.12...v4.3.13) (2026-10-28)


### Bug Fixes

* **check:** read a sphere face with curved rims on the sphere ([#2111](https://github.com/andymai/brepkit/issues/2111)) ([9c8d42a](https://github.com/andymai/brepkit/commit/9c8d42a9acbe743c23e1fc45f0fd0e7175fdb606))

## [4.3.12](https://github.com/andymai/brepkit/compare/v4.3.11...v4.3.12) (2026-10-28)


### Bug Fixes

* **operations:** accept a cut whose hole touches its face's rim at a vertex ([#2110](https://github.com/andymai/brepkit/issues/2110)) ([5e32188](https://github.com/andymai/brepkit/commit/5e321889b3de01326261b518bda3f92ab0028514))

## [4.3.11](https://github.com/andymai/brepkit/compare/v4.3.10...v4.3.11) (2026-10-28)


### Bug Fixes

* **algo:** unwrap a torus face's loops round its tube as well as its axis ([#2107](https://github.com/andymai/brepkit/issues/2107)) ([4b835a1](https://github.com/andymai/brepkit/commit/4b835a1dcc214c44cf0d58f90d952ad7347889d6))

## [4.3.10](https://github.com/andymai/brepkit/compare/v4.3.9...v4.3.10) (2026-10-28)


### Bug Fixes

* **algo:** section two spheres exactly on their radical plane ([#2106](https://github.com/andymai/brepkit/issues/2106)) ([dc8326f](https://github.com/andymai/brepkit/commit/dc8326f55d0f9bfedbcf8b06ec82b46fabbca6dc))

## [4.3.9](https://github.com/andymai/brepkit/compare/v4.3.8...v4.3.9) (2026-10-28)


### Performance

* **algo:** find a section loop's enclosing loops through a box index ([#2101](https://github.com/andymai/brepkit/issues/2101)) ([6526fa6](https://github.com/andymai/brepkit/commit/6526fa671f73e98f8703ca88d6d49b70b41f528b))
* **algo:** find the pave vertex holding a point through a spatial index ([#2104](https://github.com/andymai/brepkit/issues/2104)) ([4512542](https://github.com/andymai/brepkit/commit/4512542c432f5c218b0e500e26d869d310b37d33))
* **algo:** index the boolean classifier's ray cast by face ([#2099](https://github.com/andymai/brepkit/issues/2099)) ([ccbf66b](https://github.com/andymai/brepkit/commit/ccbf66b274d3c30d5a7ffeadb3af0a513b0e030c))
* **algo:** leave closed rims out of the collinear section dedup ([#2105](https://github.com/andymai/brepkit/issues/2105)) ([6cb7cdf](https://github.com/andymai/brepkit/commit/6cb7cdf29377fc88d25ae7f23b3a0967f21ed8df))

## [4.3.8](https://github.com/andymai/brepkit/compare/v4.3.7...v4.3.8) (2026-10-27)


### Performance

* **algo:** find nearby wire vertices through a grid when building sub-faces ([#2100](https://github.com/andymai/brepkit/issues/2100)) ([cadad40](https://github.com/andymai/brepkit/commit/cadad4086e4745d6e8e29360629d15acf72544ee))

## [4.3.7](https://github.com/andymai/brepkit/compare/v4.3.6...v4.3.7) (2026-10-27)


### Performance

* **math:** keep CDT hole removal and constraint insertion linear in hole count ([#2096](https://github.com/andymai/brepkit/issues/2096)) ([edeb88b](https://github.com/andymai/brepkit/commit/edeb88bafa93c2756a0d4956ce70e78182690f46))

## [4.3.6](https://github.com/andymai/brepkit/compare/v4.3.5...v4.3.6) (2026-10-27)


### Bug Fixes

* **operations:** keep a solid's cavities through flat chamfers and fillets ([#2090](https://github.com/andymai/brepkit/issues/2090)) ([82f79f0](https://github.com/andymai/brepkit/commit/82f79f04275cc73d75253dc57e1752e9f267f57c))

## [4.3.5](https://github.com/andymai/brepkit/compare/v4.3.4...v4.3.5) (2026-10-27)


### Bug Fixes

* **wasm:** report edges the v2 fillet and chamfer could not blend ([#2088](https://github.com/andymai/brepkit/issues/2088)) ([229a131](https://github.com/andymai/brepkit/commit/229a131b07b7ceb8ba169c2cb2ef7f624a7a5ef3))

## [4.3.4](https://github.com/andymai/brepkit/compare/v4.3.3...v4.3.4) (2026-10-27)


### Bug Fixes

* **blend:** keep a solid's cavities through a v2 fillet ([#2087](https://github.com/andymai/brepkit/issues/2087)) ([38c7473](https://github.com/andymai/brepkit/commit/38c7473910f77c88ba97e4854793a5c009257910))

## [4.3.3](https://github.com/andymai/brepkit/compare/v4.3.2...v4.3.3) (2026-10-27)


### Bug Fixes

* **math:** seed a projection beside a pole on the pole's own meridian ([#2089](https://github.com/andymai/brepkit/issues/2089)) ([46864cb](https://github.com/andymai/brepkit/commit/46864cb52e4b296196b7d8e3d5392c355bf7b0e6))

## [4.3.2](https://github.com/andymai/brepkit/compare/v4.3.1...v4.3.2) (2026-10-27)


### Bug Fixes

* **blend:** leave a chamfer's input solid as it was ([#2086](https://github.com/andymai/brepkit/issues/2086)) ([0a6110b](https://github.com/andymai/brepkit/commit/0a6110b7baf6574210642e5bb07983ec9397d283))

## [4.3.1](https://github.com/andymai/brepkit/compare/v4.3.0...v4.3.1) (2026-10-27)


### Bug Fixes

* **blend:** close a chamfer past a straight edge left in pieces ([#2073](https://github.com/andymai/brepkit/issues/2073)) ([9140bce](https://github.com/andymai/brepkit/commit/9140bce599b951c8030164e45317b5031619013c))

## [4.3.0](https://github.com/andymai/brepkit/compare/v4.2.14...v4.3.0) (2026-10-27)


### Features

* **operations:** two-distance chamfers with a reference face per edge ([#2072](https://github.com/andymai/brepkit/issues/2072)) ([75e0917](https://github.com/andymai/brepkit/commit/75e0917c9b9494963a98527e8264ff39a9ff4c66))


### Bug Fixes

* **algo:** drop a closed section lying wholly in a plane face's hole ([#2071](https://github.com/andymai/brepkit/issues/2071)) ([1f059f8](https://github.com/andymai/brepkit/commit/1f059f8b0c400ddb2a84efed31ef83b61016e834))
* **io:** read a ball or lemon written as one B-spline face bounded by a vertex ([#2070](https://github.com/andymai/brepkit/issues/2070)) ([7b4aa51](https://github.com/andymai/brepkit/commit/7b4aa51f2ecbe9402a6d69fdefae4d5290515e3b))
* **math:** evaluate curves and surfaces past degree 8 ([#2067](https://github.com/andymai/brepkit/issues/2067)) ([174a084](https://github.com/andymai/brepkit/commit/174a084cf2c9f0b3132930a0b0c29dce245d1c2c))

## [4.2.14](https://github.com/andymai/brepkit/compare/v4.2.13...v4.2.14) (2026-10-27)


### Bug Fixes

* **operations:** refuse a revolve whose profile plane is normal to the axis ([#2069](https://github.com/andymai/brepkit/issues/2069)) ([30ae460](https://github.com/andymai/brepkit/commit/30ae460dd16ca6a4417f7ed86c41b76c0b376fe0))


### Performance

* **topology:** dedupe a face's edges and vertices by scanning ([#2068](https://github.com/andymai/brepkit/issues/2068)) ([7c42f65](https://github.com/andymai/brepkit/commit/7c42f65e1deaead14335c1b10bb0138fa35177c1))

## [4.2.13](https://github.com/andymai/brepkit/compare/v4.2.12...v4.2.13) (2026-10-26)


### Bug Fixes

* **topology:** read a curved fillet band's winding in its (u, v) ([#2081](https://github.com/andymai/brepkit/issues/2081)) ([f9d55d9](https://github.com/andymai/brepkit/commit/f9d55d9947ab6c615c64634e380befaf9285570f))

## [4.2.12](https://github.com/andymai/brepkit/compare/v4.2.11...v4.2.12) (2026-10-26)


### Bug Fixes

* **blend:** round a plane-cylinder edge inside the cylinder when the plane caps it ([#2078](https://github.com/andymai/brepkit/issues/2078)) ([0d93b43](https://github.com/andymai/brepkit/commit/0d93b43aa6bff71e7350266ae9141cbf2bebcfe6))
* **operations:** measure and classify a horn torus corner through its pinch ([#2080](https://github.com/andymai/brepkit/issues/2080)) ([2a6ea95](https://github.com/andymai/brepkit/commit/2a6ea95b1f949bcfd4bda83e69ff6ef9ca711b66))

## [4.2.11](https://github.com/andymai/brepkit/compare/v4.2.10...v4.2.11) (2026-10-26)


### Bug Fixes

* **algo:** trace a holed plane face's regions when no section reaches its holes ([#2076](https://github.com/andymai/brepkit/issues/2076)) ([f27b7b8](https://github.com/andymai/brepkit/commit/f27b7b8b6bea32429a58257ae72c66371cef523f))

## [4.2.10](https://github.com/andymai/brepkit/compare/v4.2.9...v4.2.10) (2026-10-26)


### Bug Fixes

* **operations:** mesh a cylinder wall whose ruling a neighbour's vertex splits ([#2065](https://github.com/andymai/brepkit/issues/2065)) ([94f8f27](https://github.com/andymai/brepkit/commit/94f8f277fe75c377ce633b712fabe16d4afa0a98))

## [4.2.9](https://github.com/andymai/brepkit/compare/v4.2.8...v4.2.9) (2026-10-25)


### Bug Fixes

* **heal:** merge coplanar faces whose holes are closed circles ([#2053](https://github.com/andymai/brepkit/issues/2053)) ([17e56b4](https://github.com/andymai/brepkit/commit/17e56b4c0c79cfea1bd3dcad0fe45debe286e6eb))

## [4.2.8](https://github.com/andymai/brepkit/compare/v4.2.7...v4.2.8) (2026-10-25)


### Bug Fixes

* **io:** take a planar face's largest loop as its outer bound ([#2046](https://github.com/andymai/brepkit/issues/2046)) ([ccffd1b](https://github.com/andymai/brepkit/commit/ccffd1ba9510150ab16f620c2ef3de9a8fc3c27a))

## [4.2.7](https://github.com/andymai/brepkit/compare/v4.2.6...v4.2.7) (2026-10-25)


### Bug Fixes

* **io:** read a plane written facing in as brepkit builds one ([#2051](https://github.com/andymai/brepkit/issues/2051)) ([1dbe22b](https://github.com/andymai/brepkit/commit/1dbe22bcfb2268f7ff3b0cb91a253664ed9d3ad9))

## [4.2.6](https://github.com/andymai/brepkit/compare/v4.2.5...v4.2.6) (2026-10-25)


### Bug Fixes

* **algo:** count a planar face's holes in the shell orientation readings ([#2045](https://github.com/andymai/brepkit/issues/2045)) ([b57c405](https://github.com/andymai/brepkit/commit/b57c4053c9215d489c51411718110f14f0dae225))

## [4.2.5](https://github.com/andymai/brepkit/compare/v4.2.4...v4.2.5) (2026-10-25)


### Bug Fixes

* **algo:** sample a ring face on the ring, not in its hole ([#2050](https://github.com/andymai/brepkit/issues/2050)) ([4ba0251](https://github.com/andymai/brepkit/commit/4ba0251105b6bd51d726fcd604dbfa7c12a3eb67))
* **algo:** split a cylinder wall notched at its rim into bands ([#2048](https://github.com/andymai/brepkit/issues/2048)) ([acd51b1](https://github.com/andymai/brepkit/commit/acd51b148d49364737e6e9324747cf68d7f6631d))

## [4.2.4](https://github.com/andymai/brepkit/compare/v4.2.3...v4.2.4) (2026-10-25)


### Bug Fixes

* **algo:** drop a plane x cylinder line that misses the plane face ([#2049](https://github.com/andymai/brepkit/issues/2049)) ([f996fcf](https://github.com/andymai/brepkit/commit/f996fcfdabec35df944778f5b9e0e234046a8526))


### Performance

* **math:** project onto a NURBS curve's nearby spans only ([#2054](https://github.com/andymai/brepkit/issues/2054)) ([89195cc](https://github.com/andymai/brepkit/commit/89195ccd4057268b97e42f848ecd18e79a8c0af0))

## [4.2.3](https://github.com/andymai/brepkit/compare/v4.2.2...v4.2.3) (2026-10-25)


### Bug Fixes

* **io:** read a VERTEX_LOOP-bounded sphere face as two hemispheres ([#2047](https://github.com/andymai/brepkit/issues/2047)) ([d3e0b88](https://github.com/andymai/brepkit/commit/d3e0b88621ee3af6d69a73bde7336346df1a17af))
* **io:** write a NURBS edge running against its curve as same_sense .F. ([#2052](https://github.com/andymai/brepkit/issues/2052)) ([3e6bcca](https://github.com/andymai/brepkit/commit/3e6bccaf6418c8f08047ca68971516cbd825d0f9))
* **topology:** read a reversed piece of a closed NURBS loop the shorter way ([#2056](https://github.com/andymai/brepkit/issues/2056)) ([330a3c0](https://github.com/andymai/brepkit/commit/330a3c08e2710e50e8b9bd573e7945fc954a1ac3))


### Performance

* **algo:** measure distance to a cylinder or sphere directly ([#2055](https://github.com/andymai/brepkit/issues/2055)) ([5f7f483](https://github.com/andymai/brepkit/commit/5f7f48367bcba416cbb419e6109c0ae94e800d57))

## [4.2.2](https://github.com/andymai/brepkit/compare/v4.2.1...v4.2.2) (2026-10-15)


### Bug Fixes

* mesh the folded freeform panel within tolerance ([#2039](https://github.com/andymai/brepkit/issues/2039)) ([d50265d](https://github.com/andymai/brepkit/commit/d50265dcbcd252f5212b7ec596eb68ca7380bbad))

## [4.2.1](https://github.com/andymai/brepkit/compare/v4.2.0...v4.2.1) (2026-10-15)


### Bug Fixes

* **operations:** mesh v-closed NURBS faces, pole meridians and seamed sphere caps ([#2036](https://github.com/andymai/brepkit/issues/2036)) ([41c7e5f](https://github.com/andymai/brepkit/commit/41c7e5f10b9a6269a587a1cecdeffba07e3470dd))

## [4.2.0](https://github.com/andymai/brepkit/compare/v4.1.49...v4.2.0) (2026-10-14)


### Features

* **io:** read STEP units, assembly placements, surface models and seamless faces ([#2035](https://github.com/andymai/brepkit/issues/2035)) ([3405058](https://github.com/andymai/brepkit/commit/3405058e1e159f1cb0718d5966d22e06d49ea5a3))

## [4.1.49](https://github.com/andymai/brepkit/compare/v4.1.48...v4.1.49) (2026-10-11)


### Performance

* **math:** solve banded fitting systems without dense elimination ([#2030](https://github.com/andymai/brepkit/issues/2030)) ([2be0a1a](https://github.com/andymai/brepkit/commit/2be0a1a5d8cc7d684770b6c7639c53833efd0988))

## [4.1.48](https://github.com/andymai/brepkit/compare/v4.1.47...v4.1.48) (2026-10-09)


### Bug Fixes

* **algo:** split closed NURBS tubes into bands ([#2027](https://github.com/andymai/brepkit/issues/2027)) ([5963769](https://github.com/andymai/brepkit/commit/59637690c4d7430b897de36274fa31a718ddbc0d))

## [4.1.47](https://github.com/andymai/brepkit/compare/v4.1.46...v4.1.47) (2026-10-09)


### Bug Fixes

* **algo:** read a closed extrusion wall through its seam ([#2025](https://github.com/andymai/brepkit/issues/2025)) ([4f83a7c](https://github.com/andymai/brepkit/commit/4f83a7c2d373e880aa4d09bda03dbea2fc2a4368))

## [4.1.46](https://github.com/andymai/brepkit/compare/v4.1.45...v4.1.46) (2026-10-09)


### Bug Fixes

* **algo:** read plane sections against curved edges, not chords ([#2023](https://github.com/andymai/brepkit/issues/2023)) ([24f59fd](https://github.com/andymai/brepkit/commit/24f59fd9bf5341560c7821bcc21966e874eb970c))
* **math:** find corner NURBS sections and end them on edges ([#2022](https://github.com/andymai/brepkit/issues/2022)) ([b6d2d36](https://github.com/andymai/brepkit/commit/b6d2d36354c50cd602646cea78efe17c400a6735))

## [4.1.45](https://github.com/andymai/brepkit/compare/v4.1.44...v4.1.45) (2026-10-09)


### Bug Fixes

* cut a prism poking through a frustum wall exactly ([#2020](https://github.com/andymai/brepkit/issues/2020)) ([1419a01](https://github.com/andymai/brepkit/commit/1419a014286ec7255363432d3690c1ecd09639b4))
* preserve interiors of solids converted to B-splines ([#2019](https://github.com/andymai/brepkit/issues/2019)) ([5bffc6c](https://github.com/andymai/brepkit/commit/5bffc6c78cbae2404e4becc3125221e12a0835f2))

## [4.1.44](https://github.com/andymai/brepkit/compare/v4.1.43...v4.1.44) (2026-10-09)


### Bug Fixes

* **algo:** close the mitsukude lattice cuts beside corner seam notches ([#2017](https://github.com/andymai/brepkit/issues/2017)) ([d1522d0](https://github.com/andymai/brepkit/commit/d1522d0a035c3c84d9a62eda618a687daa0b8909))

## [4.1.43](https://github.com/andymai/brepkit/compare/v4.1.42...v4.1.43) (2026-10-09)


### Bug Fixes

* **algo:** close kumiko lattice cuts at the corner cylinders ([#2015](https://github.com/andymai/brepkit/issues/2015)) ([a7ccee8](https://github.com/andymai/brepkit/commit/a7ccee8001912bf51e67aebed0e130acf69b4b85))
* **algo:** keep a spindle torus corner's sections on its own tube ([#2014](https://github.com/andymai/brepkit/issues/2014)) ([68ed1d4](https://github.com/andymai/brepkit/commit/68ed1d401d96925f1ea53819402f9e47a2b1fdbb))

## [4.1.42](https://github.com/andymai/brepkit/compare/v4.1.41...v4.1.42) (2026-10-08)


### Bug Fixes

* **algo:** bound an analytic face's extent margin by the junction band ([#2012](https://github.com/andymai/brepkit/issues/2012)) ([2709180](https://github.com/andymai/brepkit/commit/270918041cd3ab2570b826d59bf32cacb330a091))

## [4.1.41](https://github.com/andymai/brepkit/compare/v4.1.40...v4.1.41) (2026-10-08)


### Bug Fixes

* **algo:** close the fillet material and clipped scoop booleans and a dovetail key slot cut ([#2005](https://github.com/andymai/brepkit/issues/2005)) ([2d18746](https://github.com/andymai/brepkit/commit/2d18746a10a9be5ccb170d22aaf917a07e559e9f))

## [4.1.40](https://github.com/andymai/brepkit/compare/v4.1.39...v4.1.40) (2026-10-08)


### Bug Fixes

* **operations:** mesh a fitted edge's ends at its vertices within a hundredth of the deflection ([#2009](https://github.com/andymai/brepkit/issues/2009)) ([717df70](https://github.com/andymai/brepkit/commit/717df70ad52b545d0b0e6dc0ff05a7a62caa8854))

## [4.1.39](https://github.com/andymai/brepkit/compare/v4.1.38...v4.1.39) (2026-10-07)


### Bug Fixes

* **algo:** carve a counterbore's rim circle into the piece around it ([#2007](https://github.com/andymai/brepkit/issues/2007)) ([c4fb4f8](https://github.com/andymai/brepkit/commit/c4fb4f824602550a2877d341e804568afda05863))

## [4.1.38](https://github.com/andymai/brepkit/compare/v4.1.37...v4.1.38) (2026-10-07)


### Bug Fixes

* **algo:** cross a section circle at a fitted wall's rulings ([#1995](https://github.com/andymai/brepkit/issues/1995)) ([bea6d5e](https://github.com/andymai/brepkit/commit/bea6d5e5b2075b8bac7577e36931a08f51cc19da))
* **algo:** keep a section circle off a plane face whose polygon it circumscribes ([#1999](https://github.com/andymai/brepkit/issues/1999)) ([65cb16e](https://github.com/andymai/brepkit/commit/65cb16e5e3ccee3d864b65b63d7e4d5fba4adb0f))
* **algo:** keep both halves of a split coaxial wall under one coincident face ([#2000](https://github.com/andymai/brepkit/issues/2000)) ([7a48890](https://github.com/andymai/brepkit/commit/7a488904ea397a6b073563e5ddc5d47e727486e1))
* **algo:** sample a ring between its outline and holes inside the ring ([#1993](https://github.com/andymai/brepkit/issues/1993)) ([336c70a](https://github.com/andymai/brepkit/commit/336c70abf4aff0d2970ff8f2909e3d0d285ab885))
* **io:** restore a captured solid's floats exactly ([#2006](https://github.com/andymai/brepkit/issues/2006)) ([1d2214a](https://github.com/andymai/brepkit/commit/1d2214a532105ddfbc37c83bf9b55cbf08fc6059))
* **math:** solve a line's NURBS crossing in (u, v, t) ([#1997](https://github.com/andymai/brepkit/issues/1997)) ([d42bc8b](https://github.com/andymai/brepkit/commit/d42bc8b2c1f98038935839d35040707b4fb1f69b))

## [4.1.37](https://github.com/andymai/brepkit/compare/v4.1.36...v4.1.37) (2026-10-07)


### Bug Fixes

* **math:** read a marched section re-traced along its chords' sag as one curve ([#2002](https://github.com/andymai/brepkit/issues/2002)) ([647397f](https://github.com/andymai/brepkit/commit/647397f899b9a58dce6e3b3912fba82b29ff5f0c))

## [4.1.36](https://github.com/andymai/brepkit/compare/v4.1.35...v4.1.36) (2026-10-07)


### Bug Fixes

* **algo:** clip a fillet material to a tapered envelope and classify trimmed extrusions exactly ([#1998](https://github.com/andymai/brepkit/issues/1998)) ([f8c4032](https://github.com/andymai/brepkit/commit/f8c4032b598bfb460e541a4aa6a49579a5bc8efc))

## [4.1.35](https://github.com/andymai/brepkit/compare/v4.1.34...v4.1.35) (2026-10-06)


### Bug Fixes

* **algo:** carry curved sections when a plate face's hole is promoted into its arrangement ([#1994](https://github.com/andymai/brepkit/issues/1994)) ([11609b6](https://github.com/andymai/brepkit/commit/11609b6edae5937a7b054365aab2fe218f469838))

## [4.1.34](https://github.com/andymai/brepkit/compare/v4.1.33...v4.1.34) (2026-10-06)


### Bug Fixes

* **algo:** fuse overlapping scoop ramps and clip a scoop into a tapered bin exactly ([#1991](https://github.com/andymai/brepkit/issues/1991)) ([015b7c7](https://github.com/andymai/brepkit/commit/015b7c7dee1ae0b193b2e6a4b01a9d9ded5f6b70))

## [4.1.33](https://github.com/andymai/brepkit/compare/v4.1.32...v4.1.33) (2026-10-05)


### Bug Fixes

* **algo:** keep the rim round a ring-shaped bin's hole when its cavity is cut out ([#1989](https://github.com/andymai/brepkit/issues/1989)) ([ab3b9fb](https://github.com/andymai/brepkit/commit/ab3b9fbfdb36d7bc84fed5af34e2795c9b2d593f))

## [4.1.32](https://github.com/andymai/brepkit/compare/v4.1.31...v4.1.32) (2026-10-05)


### Bug Fixes

* **algo:** fuse a fillet's rounding into scooped, cut-out, custom and L-shaped pockets exactly ([#1984](https://github.com/andymai/brepkit/issues/1984)) ([4a3f6ae](https://github.com/andymai/brepkit/commit/4a3f6aed33e30f62742f3a2aacad515d46b6d33e))
* **math:** meet a coaxial wall touching a torus's tube in its one exact circle ([#1983](https://github.com/andymai/brepkit/issues/1983)) ([64b8876](https://github.com/andymai/brepkit/commit/64b8876583bb68349f627ff7e840cfa817589445))

## [4.1.31](https://github.com/andymai/brepkit/compare/v4.1.30...v4.1.31) (2026-10-04)


### Bug Fixes

* **operations:** revolve each profile edge's own curve, not its chord ([#1981](https://github.com/andymai/brepkit/issues/1981)) ([325db18](https://github.com/andymai/brepkit/commit/325db18d0df08b579fc1941e4edae5764db841da))

## [4.1.30](https://github.com/andymai/brepkit/compare/v4.1.29...v4.1.30) (2026-10-04)


### Bug Fixes

* **operations:** extrude a closed curve other than a circle to exact faces ([#1979](https://github.com/andymai/brepkit/issues/1979)) ([288e45b](https://github.com/andymai/brepkit/commit/288e45b79ecd7efd15622c061d21bfa6e492e906))

## [4.1.29](https://github.com/andymai/brepkit/compare/v4.1.28...v4.1.29) (2026-10-04)


### Bug Fixes

* **algo:** meet a cylinder exactly where a rod's side rests on its wall ([#1976](https://github.com/andymai/brepkit/issues/1976)) ([c7933de](https://github.com/andymai/brepkit/commit/c7933deb8ab40af9a7c81edc219f1075bc9ce921))

## [4.1.28](https://github.com/andymai/brepkit/compare/v4.1.27...v4.1.28) (2026-10-04)


### Bug Fixes

* **io:** read a STEP face on a surface of linear extrusion ([#1973](https://github.com/andymai/brepkit/issues/1973)) ([b9c910c](https://github.com/andymai/brepkit/commit/b9c910c73c5c4fde03c5868087f9eb0a2b455214))
* **io:** read and write a STEP cone's apex and semi-angle as ISO 10303-42 defines them ([#1975](https://github.com/andymai/brepkit/issues/1975)) ([05bf1d1](https://github.com/andymai/brepkit/commit/05bf1d1212a4784456af3d422dd73c0e54acb26c))

## [4.1.27](https://github.com/andymai/brepkit/compare/v4.1.26...v4.1.27) (2026-10-04)


### Bug Fixes

* **operations:** unify faces without leaving filled holes open or closing seamless bands ([#1972](https://github.com/andymai/brepkit/issues/1972)) ([9a1a06e](https://github.com/andymai/brepkit/commit/9a1a06e394e4ecda6a00390d39312a4578718447))

## [4.1.26](https://github.com/andymai/brepkit/compare/v4.1.25...v4.1.26) (2026-10-04)


### Bug Fixes

* **io:** read a STEP edge's curve through a curve on surfaces ([#1970](https://github.com/andymai/brepkit/issues/1970)) ([2010764](https://github.com/andymai/brepkit/commit/20107644eaf27b4e6b7bfc4e338dd379192ca747))

## [4.1.25](https://github.com/andymai/brepkit/compare/v4.1.24...v4.1.25) (2026-10-04)


### Bug Fixes

* **operations:** heal closed bodies without flipping cavity planes or deleting circle discs ([#1968](https://github.com/andymai/brepkit/issues/1968)) ([4bbcd32](https://github.com/andymai/brepkit/commit/4bbcd322689f43c112d0916b8096f6e0107e1b09))

## [4.1.24](https://github.com/andymai/brepkit/compare/v4.1.23...v4.1.24) (2026-10-04)


### Bug Fixes

* **blend:** round a rod's rim past half its radius and a tube's ring-capped mouth ([#1965](https://github.com/andymai/brepkit/issues/1965)) ([c55d9bc](https://github.com/andymai/brepkit/commit/c55d9bc5ca084cb2246241b8c0562e1b78d18635))
* **math:** meet a plane resting on a torus's tube in its one exact circle ([#1967](https://github.com/andymai/brepkit/issues/1967)) ([2382bd1](https://github.com/andymai/brepkit/commit/2382bd1f3e7a74b575a89c331d4a6cc351cf7603))

## [4.1.23](https://github.com/andymai/brepkit/compare/v4.1.22...v4.1.23) (2026-10-03)


### Bug Fixes

* **algo:** build each hole of a split face once ([#1964](https://github.com/andymai/brepkit/issues/1964)) ([1d1bb87](https://github.com/andymai/brepkit/commit/1d1bb87903d1f4486d4a6d638c862fd9ca8a1f60))
* **operations:** mesh a solid in the same vertex order whatever the arena held before it ([#1962](https://github.com/andymai/brepkit/issues/1962)) ([6941b69](https://github.com/andymai/brepkit/commit/6941b69733133bfc05c01aab7aebc837bdf8fb24))

## [4.1.22](https://github.com/andymai/brepkit/compare/v4.1.21...v4.1.22) (2026-10-03)


### Bug Fixes

* **algo:** read a line split point's distance from the edge ends as a length ([#1960](https://github.com/andymai/brepkit/issues/1960)) ([a15a56d](https://github.com/andymai/brepkit/commit/a15a56d6606da143c1569c1ef390ce8c904ead3e))

## [4.1.21](https://github.com/andymai/brepkit/compare/v4.1.20...v4.1.21) (2026-10-03)


### Bug Fixes

* **algo:** close the hinge lid's stop intersect: trim its lip strip at curved plane edges, drop plane lines the faces never share, and cap against the faces on the loop ([#1957](https://github.com/andymai/brepkit/issues/1957)) ([e5d5861](https://github.com/andymai/brepkit/commit/e5d5861b5515a42ac2418af75cf82b4d0d9cac7e))

## [4.1.20](https://github.com/andymai/brepkit/compare/v4.1.19...v4.1.20) (2026-10-03)


### Bug Fixes

* **algo:** keep a section run along an opposing face's edge where the face across it lies on the curved face being split ([#1955](https://github.com/andymai/brepkit/issues/1955)) ([d50c645](https://github.com/andymai/brepkit/commit/d50c6452048537f3f8232418a907ae16a4ea791c))

## [4.1.19](https://github.com/andymai/brepkit/compare/v4.1.18...v4.1.19) (2026-10-03)


### Bug Fixes

* **algo:** read same-domain tiles side by side as one side of their pair ([#1953](https://github.com/andymai/brepkit/issues/1953)) ([d03f7a6](https://github.com/andymai/brepkit/commit/d03f7a6185c131971bfceba54a8ad24eb717654b))

## [4.1.18](https://github.com/andymai/brepkit/compare/v4.1.17...v4.1.18) (2026-10-02)


### Bug Fixes

* **algo:** split a section circle that runs off a plane face, and keep promoted rim pieces whole ([#1949](https://github.com/andymai/brepkit/issues/1949)) ([c86eb59](https://github.com/andymai/brepkit/commit/c86eb59e6947ebe213ca4b037004f6cc1d5c786e))

## [4.1.17](https://github.com/andymai/brepkit/compare/v4.1.16...v4.1.17) (2026-10-02)


### Bug Fixes

* **algo:** read a hole's winding by its arcs and weave holes that arcs end on ([#1947](https://github.com/andymai/brepkit/issues/1947)) ([98c616e](https://github.com/andymai/brepkit/commit/98c616ebfc6291e2ef1d955455f11f95a1a86681))

## [4.1.16](https://github.com/andymai/brepkit/compare/v4.1.15...v4.1.16) (2026-10-02)


### Bug Fixes

* **algo:** keep the hinge swing's knuckle contacts exact ([#1945](https://github.com/andymai/brepkit/issues/1945)) ([15d87c1](https://github.com/andymai/brepkit/commit/15d87c13cf9ccc3efd6c766da6563e7e9b059e17))

## [4.1.15](https://github.com/andymai/brepkit/compare/v4.1.14...v4.1.15) (2026-10-02)


### Bug Fixes

* **algo:** end plane x cylinder arcs at the cylinder face's own wires ([#1935](https://github.com/andymai/brepkit/issues/1935)) ([90e8608](https://github.com/andymai/brepkit/commit/90e86087fdc1385d48fa941f73b3e6d02419bfee))

## [4.1.14](https://github.com/andymai/brepkit/compare/v4.1.13...v4.1.14) (2026-10-02)


### Bug Fixes

* **algo:** return the empty solid for an intersect that selects nothing ([#1941](https://github.com/andymai/brepkit/issues/1941)) ([2f05406](https://github.com/andymai/brepkit/commit/2f0540694dbb107fba770f89db2e37c870cda52b))

## [4.1.13](https://github.com/andymai/brepkit/compare/v4.1.12...v4.1.13) (2026-10-02)


### Bug Fixes

* **algo:** keep the hinge lid's keyhole pin cuts exact ([#1940](https://github.com/andymai/brepkit/issues/1940)) ([588091a](https://github.com/andymai/brepkit/commit/588091a495d888963f97f19c794f6702e1ea8cd7))

## [4.1.12](https://github.com/andymai/brepkit/compare/v4.1.11...v4.1.12) (2026-10-01)


### Bug Fixes

* **algo:** keep the hinge lid's bores and the bin's clearance cut exact ([#1937](https://github.com/andymai/brepkit/issues/1937)) ([b2a9d37](https://github.com/andymai/brepkit/commit/b2a9d372e8ad89ea3714f013660f411696e7e565))


### Performance

* **algo:** skip same-domain overlap tests for coplanar outlines that only touch ([#1936](https://github.com/andymai/brepkit/issues/1936)) ([1dc92ea](https://github.com/andymai/brepkit/commit/1dc92ea1583430c5593312cd2138317951eb9a3f))

## [4.1.11](https://github.com/andymai/brepkit/compare/v4.1.10...v4.1.11) (2026-10-01)


### Bug Fixes

* **algo:** keep the first kumiko band's compound cut exact ([#1933](https://github.com/andymai/brepkit/issues/1933)) ([620e2a8](https://github.com/andymai/brepkit/commit/620e2a898c534d80490a0cbf74aa191b855307db))

## [4.1.10](https://github.com/andymai/brepkit/compare/v4.1.9...v4.1.10) (2026-10-01)


### Bug Fixes

* **operations:** cut a compound batch once when its box-by-box cuts cannot stay exact ([#1931](https://github.com/andymai/brepkit/issues/1931)) ([5286d70](https://github.com/andymai/brepkit/commit/5286d70956286b80881bee9f75c53dccc9a30d62))

## [4.1.9](https://github.com/andymai/brepkit/compare/v4.1.8...v4.1.9) (2026-10-01)


### Bug Fixes

* **algo:** keep the kumiko compound cut exact by cutting box by box ([#1929](https://github.com/andymai/brepkit/issues/1929)) ([fbb3f69](https://github.com/andymai/brepkit/commit/fbb3f69dd873d84a83586d8562a75a73b858259b))

## [4.1.8](https://github.com/andymai/brepkit/compare/v4.1.7...v4.1.8) (2026-10-01)


### Bug Fixes

* **algo:** keep the kumiko slot boxes exact when cut one after another ([#1926](https://github.com/andymai/brepkit/issues/1926)) ([bbac432](https://github.com/andymai/brepkit/commit/bbac4323b46588eba7ac3972f746fa81d3ceeed4))

## [4.1.7](https://github.com/andymai/brepkit/compare/v4.1.6...v4.1.7) (2026-10-01)


### Bug Fixes

* **algo:** keep kumiko slot-box cuts exact on the strut-cut band ([#1924](https://github.com/andymai/brepkit/issues/1924)) ([8b2626b](https://github.com/andymai/brepkit/commit/8b2626b79925db95b0641dd1e1de6fa92ed178a0))

## [4.1.6](https://github.com/andymai/brepkit/compare/v4.1.5...v4.1.6) (2026-10-01)


### Bug Fixes

* **math:** march a surface section to the patch edge and keep its trace order ([#1921](https://github.com/andymai/brepkit/issues/1921)) ([143680c](https://github.com/andymai/brepkit/commit/143680ca8b776cb01afc4071270e35b255550399))

## [4.1.5](https://github.com/andymai/brepkit/compare/v4.1.4...v4.1.5) (2026-09-30)


### Bug Fixes

* **algo:** slice a wall whose NURBS rim runs past its vertices ([#1917](https://github.com/andymai/brepkit/issues/1917)) ([10410a5](https://github.com/andymai/brepkit/commit/10410a5a6b35db70c5e4e0f4d2889c5aead82384))
* **algo:** trim a plane x NURBS section to the plane face's straight edges ([#1919](https://github.com/andymai/brepkit/issues/1919)) ([1753b56](https://github.com/andymai/brepkit/commit/1753b56383acd4643896ead3decb0e2b4c19090c))

## [4.1.4](https://github.com/andymai/brepkit/compare/v4.1.3...v4.1.4) (2026-09-30)


### Bug Fixes

* **algo:** correct torus boolean splitting and measurement ([#1914](https://github.com/andymai/brepkit/issues/1914)) ([6a3d9b9](https://github.com/andymai/brepkit/commit/6a3d9b9de378bfff3cdf91e0cf5e3ba3f0eb8b7c))

## [4.1.3](https://github.com/andymai/brepkit/compare/v4.1.2...v4.1.3) (2026-09-30)


### Performance

* **algo:** prune nurbs vertex-face checks with control bounds ([#1915](https://github.com/andymai/brepkit/issues/1915)) ([a1abdbf](https://github.com/andymai/brepkit/commit/a1abdbf8141ad7023e24c1153b688f7775cf6cff))

## [4.1.2](https://github.com/andymai/brepkit/compare/v4.1.1...v4.1.2) (2026-09-30)


### Performance

* **algo:** prune line to NURBS EF checks with control hulls ([#1911](https://github.com/andymai/brepkit/issues/1911)) ([5149a71](https://github.com/andymai/brepkit/commit/5149a71dbe791374e30feac3a09fd44f5248ef00))

## [4.1.1](https://github.com/andymai/brepkit/compare/v4.1.0...v4.1.1) (2026-09-30)


### Bug Fixes

* **algo:** make turned-octant ball-box booleans exact when the floor rides the seam ([#1909](https://github.com/andymai/brepkit/issues/1909)) ([2c305ad](https://github.com/andymai/brepkit/commit/2c305ad4fae25bc0329e1e2cda8aa28c99b2db6d))
* **algo:** sample sphere bands inside their split regions ([#1910](https://github.com/andymai/brepkit/issues/1910)) ([2860a4e](https://github.com/andymai/brepkit/commit/2860a4e7e40a7ac52720bd33c33095f384e68994))

## [4.1.0](https://github.com/andymai/brepkit/compare/v4.0.90...v4.1.0) (2026-09-29)


### Features

* **algo:** build exact sphere lunes and polar cap hole patches ([#1907](https://github.com/andymai/brepkit/issues/1907)) ([0c929f8](https://github.com/andymai/brepkit/commit/0c929f8c08e7ee034ecf6436c27ddec1e25e0fe9))

## [4.0.90](https://github.com/andymai/brepkit/compare/v4.0.89...v4.0.90) (2026-09-28)


### Bug Fixes

* **operations:** send a sphere collar with a wide floor gap to the CDT ([#1903](https://github.com/andymai/brepkit/issues/1903)) ([0af4af2](https://github.com/andymai/brepkit/commit/0af4af293d1efbd2001f16287da62cbcf6fafb93))

## [4.0.89](https://github.com/andymai/brepkit/compare/v4.0.88...v4.0.89) (2026-09-28)


### Bug Fixes

* **operations:** part the chords two faces lay across the same narrow gap ([#1901](https://github.com/andymai/brepkit/issues/1901)) ([58ec3a3](https://github.com/andymai/brepkit/commit/58ec3a3339dc67ecf26892ce0abf0448faa1d3df))

## [4.0.88](https://github.com/andymai/brepkit/compare/v4.0.87...v4.0.88) (2026-09-28)


### Bug Fixes

* **algo:** seed and section a frustum cap's thin ring exactly ([#1897](https://github.com/andymai/brepkit/issues/1897)) ([eb31f3e](https://github.com/andymai/brepkit/commit/eb31f3e897a8801504444ca8025daa60125981a0))

## [4.0.87](https://github.com/andymai/brepkit/compare/v4.0.86...v4.0.87) (2026-09-28)


### Bug Fixes

* **algo:** split a wall's circle where it crosses an oblique ellipse rim ([#1900](https://github.com/andymai/brepkit/issues/1900)) ([53cd9ec](https://github.com/andymai/brepkit/commit/53cd9ec9ea7db0c747e54d24106c7f62282479a8))

## [4.0.86](https://github.com/andymai/brepkit/compare/v4.0.85...v4.0.86) (2026-09-28)


### Bug Fixes

* **operations:** sample a floor's arc finer where a hole passes nearer than its sag ([#1894](https://github.com/andymai/brepkit/issues/1894)) ([b67cb58](https://github.com/andymai/brepkit/commit/b67cb5814d20489fbf292563240f921c62f969bf))

## [4.0.85](https://github.com/andymai/brepkit/compare/v4.0.84...v4.0.85) (2026-09-28)


### Bug Fixes

* **operations:** refute a ball's containment when its centre nears the boundary ([#1892](https://github.com/andymai/brepkit/issues/1892)) ([b192f46](https://github.com/andymai/brepkit/commit/b192f4617a8680b1af32d2342c8391d066478921))

## [4.0.84](https://github.com/andymai/brepkit/compare/v4.0.83...v4.0.84) (2026-09-28)


### Bug Fixes

* **operations:** place a seamed wall's seam copies from the seam's own vertex ([#1890](https://github.com/andymai/brepkit/issues/1890)) ([fd89741](https://github.com/andymai/brepkit/commit/fd897416657fa25835683874750d7c4ba444585f))

## [4.0.83](https://github.com/andymai/brepkit/compare/v4.0.82...v4.0.83) (2026-09-28)


### Bug Fixes

* **operations:** mesh a cone or cylinder patch a section bounds through the local mesher ([#1888](https://github.com/andymai/brepkit/issues/1888)) ([5055d1a](https://github.com/andymai/brepkit/commit/5055d1a54fb96ff5cbb3eb5207da6f7df97765a6))

## [4.0.82](https://github.com/andymai/brepkit/compare/v4.0.81...v4.0.82) (2026-09-28)


### Bug Fixes

* **math:** trace a ball holding a cone's apex as one loop round the cone ([#1884](https://github.com/andymai/brepkit/issues/1884)) ([4ae3f27](https://github.com/andymai/brepkit/commit/4ae3f27a9ecb995848df7a1700c9cd20cf48eec9))

## [4.0.81](https://github.com/andymai/brepkit/compare/v4.0.80...v4.0.81) (2026-09-28)


### Bug Fixes

* **operations:** give the developable wall mesher 32 refinement passes ([#1883](https://github.com/andymai/brepkit/issues/1883)) ([748eebb](https://github.com/andymai/brepkit/commit/748eebbd9d064200856a35886a89e3973761f25a))

## [4.0.80](https://github.com/andymai/brepkit/compare/v4.0.79...v4.0.80) (2026-09-28)


### Bug Fixes

* **algo:** let a pointed cone's apex stand in for a rim around seam-straddling holes ([#1880](https://github.com/andymai/brepkit/issues/1880)) ([d18388c](https://github.com/andymai/brepkit/commit/d18388cdb3a8285731f15a9feff08a21e96bcbb0))
* **operations:** mesh a wall a section loop winds round in its developed metric ([#1881](https://github.com/andymai/brepkit/issues/1881)) ([aa549c0](https://github.com/andymai/brepkit/commit/aa549c0ca42e63a10202b5de0453bd5094ddb8ae))

## [4.0.79](https://github.com/andymai/brepkit/compare/v4.0.78...v4.0.79) (2026-09-28)


### Bug Fixes

* **math:** trace a ball beside a cone over the generators that reach it ([#1878](https://github.com/andymai/brepkit/issues/1878)) ([16246f0](https://github.com/andymai/brepkit/commit/16246f0994bbb6a7081ea487769c44c723cf5b15))

## [4.0.78](https://github.com/andymai/brepkit/compare/v4.0.77...v4.0.78) (2026-09-28)


### Bug Fixes

* **math:** trace a parallel rod's whole loop through a cone along its rulings ([#1876](https://github.com/andymai/brepkit/issues/1876)) ([378132d](https://github.com/andymai/brepkit/commit/378132d59039c792fd3cdb2655642930b146ba07))

## [4.0.77](https://github.com/andymai/brepkit/compare/v4.0.76...v4.0.77) (2026-09-28)


### Bug Fixes

* **algo:** cut a section window at its own seam crossings ([#1873](https://github.com/andymai/brepkit/issues/1873)) ([752acf8](https://github.com/andymai/brepkit/commit/752acf82bdebb466406562f333293db1ce75e4c5))

## [4.0.76](https://github.com/andymai/brepkit/compare/v4.0.75...v4.0.76) (2026-09-28)


### Bug Fixes

* **algo:** seed a thin ring's interior point from its rim's vertices ([#1872](https://github.com/andymai/brepkit/issues/1872)) ([f88b806](https://github.com/andymai/brepkit/commit/f88b806033c6736cc38a90f3570cde5d960a49a5))

## [4.0.75](https://github.com/andymai/brepkit/compare/v4.0.74...v4.0.75) (2026-09-28)


### Bug Fixes

* **algo:** meet a ball on a cone's axis in exact circles ([#1870](https://github.com/andymai/brepkit/issues/1870)) ([ccee002](https://github.com/andymai/brepkit/commit/ccee00288cac23eed7d0f008a9807418f8dcda60))

## [4.0.74](https://github.com/andymai/brepkit/compare/v4.0.73...v4.0.74) (2026-09-27)


### Bug Fixes

* **math:** trace a tapered pin through a ball along the pin's generators ([#1868](https://github.com/andymai/brepkit/issues/1868)) ([65fc4d0](https://github.com/andymai/brepkit/commit/65fc4d0d50884a0c9f775e479f260ea4b127118a))

## [4.0.73](https://github.com/andymai/brepkit/compare/v4.0.72...v4.0.73) (2026-09-27)


### Bug Fixes

* **math:** trace a rod through a ring's tube along the rod's rulings ([#1865](https://github.com/andymai/brepkit/issues/1865)) ([38500fe](https://github.com/andymai/brepkit/commit/38500fe88f3684ed427471c35ff6baa5a239e1cd))

## [4.0.72](https://github.com/andymai/brepkit/compare/v4.0.71...v4.0.72) (2026-09-27)


### Bug Fixes

* **math:** trace an oblique cone and cylinder along the cylinder's rulings ([#1863](https://github.com/andymai/brepkit/issues/1863)) ([6ce871b](https://github.com/andymai/brepkit/commit/6ce871b4b0dca228064e0a99164f31e5bdea8c12))

## [4.0.71](https://github.com/andymai/brepkit/compare/v4.0.70...v4.0.71) (2026-09-27)


### Bug Fixes

* **algo:** split a mirrored cylinder wall whose rims run against its u ([#1861](https://github.com/andymai/brepkit/issues/1861)) ([a362670](https://github.com/andymai/brepkit/commit/a362670b645a2ee941ff2241e95f2dc712b0555c))

## [4.0.70](https://github.com/andymai/brepkit/compare/v4.0.69...v4.0.70) (2026-09-27)


### Bug Fixes

* **operations:** classify points with the check crate's ray cast ([#1858](https://github.com/andymai/brepkit/issues/1858)) ([7727d46](https://github.com/andymai/brepkit/commit/7727d460f0b935ab26ba4bdb7ab7ab55277894d3))

## [4.0.69](https://github.com/andymai/brepkit/compare/v4.0.68...v4.0.69) (2026-09-27)


### Bug Fixes

* **heal:** turn a recognized face over when its NURBS normal opposes the new surface ([#1854](https://github.com/andymai/brepkit/issues/1854)) ([5571574](https://github.com/andymai/brepkit/commit/55715748750614a12063a4395db5a5d2f12111eb))

## [4.0.68](https://github.com/andymai/brepkit/compare/v4.0.67...v4.0.68) (2026-09-27)


### Bug Fixes

* **check:** read a plane hit against its face's own lines and arcs ([#1851](https://github.com/andymai/brepkit/issues/1851)) ([3efdb90](https://github.com/andymai/brepkit/commit/3efdb90d4e7dfbfe6945470ac40fb3c798a36fc4))

## [4.0.67](https://github.com/andymai/brepkit/compare/v4.0.66...v4.0.67) (2026-09-27)


### Bug Fixes

* **check:** measure point-to-solid distance to faces as trimmed ([#1852](https://github.com/andymai/brepkit/issues/1852)) ([f43a020](https://github.com/andymai/brepkit/commit/f43a020fcc161a5d7253b08781872ca030e0591c))

## [4.0.66](https://github.com/andymai/brepkit/compare/v4.0.65...v4.0.66) (2026-09-27)


### Bug Fixes

* **algo:** keep a solid's co-endpoint edges apart ([#1849](https://github.com/andymai/brepkit/issues/1849)) ([85228bd](https://github.com/andymai/brepkit/commit/85228bd25d664e4c096c7e2b31e3284b0a287c3b))

## [4.0.65](https://github.com/andymai/brepkit/compare/v4.0.64...v4.0.65) (2026-09-27)


### Bug Fixes

* **algo:** sample a notched loop's piece inside the loop ([#1846](https://github.com/andymai/brepkit/issues/1846)) ([e0102bb](https://github.com/andymai/brepkit/commit/e0102bb885ec2a25383fe53a61637c4f9d7567b4))

## [4.0.64](https://github.com/andymai/brepkit/compare/v4.0.63...v4.0.64) (2026-09-27)


### Bug Fixes

* **offset:** build offsets and shells of analytic solids exact ([#1844](https://github.com/andymai/brepkit/issues/1844)) ([6f5d7bf](https://github.com/andymai/brepkit/commit/6f5d7bff777b9784c5056bd35c68a7fddc559424))

## [4.0.63](https://github.com/andymai/brepkit/compare/v4.0.62...v4.0.63) (2026-09-27)


### Bug Fixes

* **operations:** revolve a profile touching the axis part way ([#1842](https://github.com/andymai/brepkit/issues/1842)) ([634a8ab](https://github.com/andymai/brepkit/commit/634a8ab0dd9f6b17526fff387ef667168aa5c083))

## [4.0.62](https://github.com/andymai/brepkit/compare/v4.0.61...v4.0.62) (2026-09-27)


### Bug Fixes

* **algo:** fail the assembly instead of dropping a real piece of a face as a sliver ([#1841](https://github.com/andymai/brepkit/issues/1841)) ([bdb474b](https://github.com/andymai/brepkit/commit/bdb474b903c7ba16e40ade17d537206e8582765d))

## [4.0.61](https://github.com/andymai/brepkit/compare/v4.0.60...v4.0.61) (2026-09-27)


### Bug Fixes

* **operations:** revolve a curved profile edge into curved rings ([#1838](https://github.com/andymai/brepkit/issues/1838)) ([fdddb4f](https://github.com/andymai/brepkit/commit/fdddb4fcf09e3d975847edb282342f92d322ba25))

## [4.0.60](https://github.com/andymai/brepkit/compare/v4.0.59...v4.0.60) (2026-09-27)


### Bug Fixes

* **operations:** join a hole round the pole along its clearest seam ([#1834](https://github.com/andymai/brepkit/issues/1834)) ([c3894e8](https://github.com/andymai/brepkit/commit/c3894e8457ff8ba71334f87bfce9e7d3dbb4f3bb))

## [4.0.59](https://github.com/andymai/brepkit/compare/v4.0.58...v4.0.59) (2026-09-27)


### Bug Fixes

* **algo:** keep a solid's cavity through booleans with a box ([#1836](https://github.com/andymai/brepkit/issues/1836)) ([e5cfbb7](https://github.com/andymai/brepkit/commit/e5cfbb7e95c863fdd93e487e00f8b951287036d2))

## [4.0.58](https://github.com/andymai/brepkit/compare/v4.0.57...v4.0.58) (2026-09-27)


### Bug Fixes

* **algo:** keep a ball's equator circle off the hemispheres a coplanar box face meets ([#1832](https://github.com/andymai/brepkit/issues/1832)) ([3d04550](https://github.com/andymai/brepkit/commit/3d04550db0ca87acabc60fe10cd1dd8e4ce67e23))

## [4.0.57](https://github.com/andymai/brepkit/compare/v4.0.56...v4.0.57) (2026-09-27)


### Bug Fixes

* **operations:** mesh a sphere face's loop through a pole along the pole's row ([#1831](https://github.com/andymai/brepkit/issues/1831)) ([893520b](https://github.com/andymai/brepkit/commit/893520bc69a076a2bcf814ce6a282375c12584d5))

## [4.0.56](https://github.com/andymai/brepkit/compare/v4.0.55...v4.0.56) (2026-09-27)


### Bug Fixes

* **algo:** split a section arc between two seam crossings at its midpoint ([#1829](https://github.com/andymai/brepkit/issues/1829)) ([f088388](https://github.com/andymai/brepkit/commit/f08838897fb0f24bf1951e0db20597c27a8a5959))

## [4.0.55](https://github.com/andymai/brepkit/compare/v4.0.54...v4.0.55) (2026-09-27)


### Bug Fixes

* **algo:** split a hemisphere along one chain of arcs across its seam ([#1826](https://github.com/andymai/brepkit/issues/1826)) ([00fb62b](https://github.com/andymai/brepkit/commit/00fb62b1b4d1b94d5b3e90d3da1cc11debbd4010))

## [4.0.54](https://github.com/andymai/brepkit/compare/v4.0.53...v4.0.54) (2026-09-27)


### Bug Fixes

* **operations:** start a sphere face's pole closure clear of its boundary ([#1825](https://github.com/andymai/brepkit/issues/1825)) ([8811475](https://github.com/andymai/brepkit/commit/8811475424f6e585e99b0d1787fe1ffaa15304dd))

## [4.0.53](https://github.com/andymai/brepkit/compare/v4.0.52...v4.0.53) (2026-09-27)


### Bug Fixes

* **algo:** keep the corner patches a column entering the ball from below leaves ([#1823](https://github.com/andymai/brepkit/issues/1823)) ([0c91bc6](https://github.com/andymai/brepkit/commit/0c91bc6989b3f3c8db2b5e4667a4f454ac57281e))

## [4.0.52](https://github.com/andymai/brepkit/compare/v4.0.51...v4.0.52) (2026-09-27)


### Bug Fixes

* **algo:** split a hemisphere between two chains of arcs ([#1821](https://github.com/andymai/brepkit/issues/1821)) ([db74093](https://github.com/andymai/brepkit/commit/db74093bf63e75d6eb032801fc0c60e137bfecef))

## [4.0.51](https://github.com/andymai/brepkit/compare/v4.0.50...v4.0.51) (2026-09-27)


### Bug Fixes

* **operations:** keep the ball less a column whose corner lies inside it ([#1819](https://github.com/andymai/brepkit/issues/1819)) ([19e6b9d](https://github.com/andymai/brepkit/commit/19e6b9d1b5e1984a345ae17bdfed0d7368068fb1))

## [4.0.50](https://github.com/andymai/brepkit/compare/v4.0.49...v4.0.50) (2026-09-27)


### Bug Fixes

* **operations:** count a face's boundary pieces, not its wires, in the Euler check ([#1817](https://github.com/andymai/brepkit/issues/1817)) ([f47ea91](https://github.com/andymai/brepkit/commit/f47ea914225894819443ce21f8522e64524e80ef))
* **operations:** measure a solid of planes and quadrics along its faces' boundaries ([#1815](https://github.com/andymai/brepkit/issues/1815)) ([7828640](https://github.com/andymai/brepkit/commit/782864093ad55c32e413c29e14aff93208306774))

## [4.0.49](https://github.com/andymai/brepkit/compare/v4.0.48...v4.0.49) (2026-09-27)


### Bug Fixes

* **algo:** keep a section circle's crossings with a boundary that is not inscribed in it ([#1814](https://github.com/andymai/brepkit/issues/1814)) ([518ff46](https://github.com/andymai/brepkit/commit/518ff461e1afabc2c23eee809014eaaca32fc4e0))

## [4.0.48](https://github.com/andymai/brepkit/compare/v4.0.47...v4.0.48) (2026-09-27)


### Bug Fixes

* **check:** integrate cylinder, cone and sphere faces along their wires' own curves ([#1812](https://github.com/andymai/brepkit/issues/1812)) ([352aa3a](https://github.com/andymai/brepkit/commit/352aa3ab7e191afd4dc2e636a495e74e5df46d45))

## [4.0.47](https://github.com/andymai/brepkit/compare/v4.0.46...v4.0.47) (2026-09-27)


### Bug Fixes

* **algo:** sample a sphere piece's interior in one u window ([#1809](https://github.com/andymai/brepkit/issues/1809)) ([77bb3f7](https://github.com/andymai/brepkit/commit/77bb3f7c7c4e14fd419ac7e847d608bd3fa233fb))

## [4.0.46](https://github.com/andymai/brepkit/compare/v4.0.45...v4.0.46) (2026-09-27)


### Bug Fixes

* **algo:** read a sphere face that planes do not bound by its own wires ([#1807](https://github.com/andymai/brepkit/issues/1807)) ([d7d4516](https://github.com/andymai/brepkit/commit/d7d45168ddd4af5852d3824df2eb4b66d0b367b9))

## [4.0.45](https://github.com/andymai/brepkit/compare/v4.0.44...v4.0.45) (2026-09-26)


### Performance

* **operations:** build the result's ray-cast geometry once in the Cut gate ([#1806](https://github.com/andymai/brepkit/issues/1806)) ([ca6de1e](https://github.com/andymai/brepkit/commit/ca6de1e43f5a58e0ac4ff08b7497c87e0494f1c6))

## [4.0.44](https://github.com/andymai/brepkit/compare/v4.0.43...v4.0.44) (2026-09-26)


### Bug Fixes

* **operations:** keep a Cut's piece that rings the tool ([#1804](https://github.com/andymai/brepkit/issues/1804)) ([1e54dfe](https://github.com/andymai/brepkit/commit/1e54dfe21412c32d718bc0dd235fed12abd58f50))

## [4.0.43](https://github.com/andymai/brepkit/compare/v4.0.42...v4.0.43) (2026-09-26)


### Bug Fixes

* **algo:** read cone and cylinder faces against their own wires in the ray cast ([#1798](https://github.com/andymai/brepkit/issues/1798)) ([967901b](https://github.com/andymai/brepkit/commit/967901b8c77ef73501eb01a451bfc3ab885f7a94))

## [4.0.42](https://github.com/andymai/brepkit/compare/v4.0.41...v4.0.42) (2026-09-26)


### Bug Fixes

* **check:** integrate a plane face along its edges' own curves ([#1799](https://github.com/andymai/brepkit/issues/1799)) ([5caf87e](https://github.com/andymai/brepkit/commit/5caf87e7c89cdde33eb5ecf06654ab1890fbc58d))

## [4.0.41](https://github.com/andymai/brepkit/compare/v4.0.40...v4.0.41) (2026-09-26)


### Bug Fixes

* **algo:** keep a ball's lunes past a column, read results in pieces as valid ([#1792](https://github.com/andymai/brepkit/issues/1792)) ([ee5bf4b](https://github.com/andymai/brepkit/commit/ee5bf4b5e69246ab1cc808264ece8dad6d60d33a))

## [4.0.40](https://github.com/andymai/brepkit/compare/v4.0.39...v4.0.40) (2026-09-26)


### Bug Fixes

* **operations:** extrude and measure arcs past half a turn along their own span ([#1796](https://github.com/andymai/brepkit/issues/1796)) ([cd5753e](https://github.com/andymai/brepkit/commit/cd5753eaa919738f9bf2b3dfb25517405c9528ee))

## [4.0.39](https://github.com/andymai/brepkit/compare/v4.0.38...v4.0.39) (2026-09-26)


### Bug Fixes

* **algo:** read a ball's hole by its planes and a plane face's arcs exactly in the ray cast ([#1794](https://github.com/andymai/brepkit/issues/1794)) ([0ae17eb](https://github.com/andymai/brepkit/commit/0ae17ebebc4d0ab2a5b08939655bd893721d7d9a))

## [4.0.38](https://github.com/andymai/brepkit/compare/v4.0.37...v4.0.38) (2026-09-26)


### Bug Fixes

* **math:** correct NURBS derivatives, curve projection and curvature sampling ([#1789](https://github.com/andymai/brepkit/issues/1789)) ([43cc986](https://github.com/andymai/brepkit/commit/43cc986353a14e3cde69ea0504b1dd8806f070ea))

## [4.0.37](https://github.com/andymai/brepkit/compare/v4.0.36...v4.0.37) (2026-09-26)


### Bug Fixes

* **algo:** read a ball's collar by its planes in the engine ray cast ([#1791](https://github.com/andymai/brepkit/issues/1791)) ([0fa3441](https://github.com/andymai/brepkit/commit/0fa34417b8ffa032bce33676ed7b8adfef45f120))
* **algo:** split a rod's floor arc that spans a plate edge, bound curved solids ([#1787](https://github.com/andymai/brepkit/issues/1787)) ([5a26d8e](https://github.com/andymai/brepkit/commit/5a26d8e894767bf800b75173156182d77f502772))

## [4.0.36](https://github.com/andymai/brepkit/compare/v4.0.35...v4.0.36) (2026-09-26)


### Bug Fixes

* **algo:** keep a bored ball's bore through a box holding its pole ([#1785](https://github.com/andymai/brepkit/issues/1785)) ([ef6d8b2](https://github.com/andymai/brepkit/commit/ef6d8b223c974ed6129e32fa5151a0c6302682bf))


### Performance

* **math:** project onto a NURBS curve without decomposing it ([#1786](https://github.com/andymai/brepkit/issues/1786)) ([37ac0ae](https://github.com/andymai/brepkit/commit/37ac0ae5bf565201d490a47d46a665c743d8068c))

## [4.0.35](https://github.com/andymai/brepkit/compare/v4.0.34...v4.0.35) (2026-09-26)


### Bug Fixes

* **operations:** measure a sphere patch around the pole by its loop ([#1782](https://github.com/andymai/brepkit/issues/1782)) ([f76f731](https://github.com/andymai/brepkit/commit/f76f731bc877a34fc989074d1e56a3da9b47198d))

## [4.0.34](https://github.com/andymai/brepkit/compare/v4.0.33...v4.0.34) (2026-09-26)


### Bug Fixes

* **operations:** mesh and measure a wall notched across its seam ([#1781](https://github.com/andymai/brepkit/issues/1781)) ([f31d75a](https://github.com/andymai/brepkit/commit/f31d75a54710825a8fac52b9ca8b98a9424de9a2))

## [4.0.33](https://github.com/andymai/brepkit/compare/v4.0.32...v4.0.33) (2026-09-26)


### Bug Fixes

* **algo:** sample a sphere patch around the pole near the pole ([#1779](https://github.com/andymai/brepkit/issues/1779)) ([5391f75](https://github.com/andymai/brepkit/commit/5391f75e3f35154ff54717479a1fd589dda83d43))

## [4.0.32](https://github.com/andymai/brepkit/compare/v4.0.31...v4.0.32) (2026-09-26)


### Bug Fixes

* **algo:** keep a turned or mirrored ball's booleans exact ([#1775](https://github.com/andymai/brepkit/issues/1775)) ([b67b427](https://github.com/andymai/brepkit/commit/b67b427f794ae07d864ef6e7ca5b8e7ef845b3d6))

## [4.0.31](https://github.com/andymai/brepkit/compare/v4.0.30...v4.0.31) (2026-09-25)


### Bug Fixes

* **check:** read a sphere face by its boundary planes ([#1776](https://github.com/andymai/brepkit/issues/1776)) ([9db7024](https://github.com/andymai/brepkit/commit/9db702492452a3678116c7ced3cbf17cb9384dfd))

## [4.0.30](https://github.com/andymai/brepkit/compare/v4.0.29...v4.0.30) (2026-09-25)


### Bug Fixes

* **algo:** hand a faceted equator's arc to both hemispheres ([#1773](https://github.com/andymai/brepkit/issues/1773)) ([57402c2](https://github.com/andymai/brepkit/commit/57402c2d6cda4480ff92f46db764c199336206d6))

## [4.0.29](https://github.com/andymai/brepkit/compare/v4.0.28...v4.0.29) (2026-09-25)


### Bug Fixes

* **algo:** keep a ball's octant exact through a second boolean ([#1767](https://github.com/andymai/brepkit/issues/1767)) ([74c3bc3](https://github.com/andymai/brepkit/commit/74c3bc3b184ed0acc592c3e9771f30f00bd443cd))

## [4.0.28](https://github.com/andymai/brepkit/compare/v4.0.27...v4.0.28) (2026-09-25)


### Bug Fixes

* **check:** read a reversed face's side from its wire ([#1768](https://github.com/andymai/brepkit/issues/1768)) ([3cdc0c7](https://github.com/andymai/brepkit/commit/3cdc0c7a402f27e181e6c04cd922ce87cd7c24a9))

## [4.0.27](https://github.com/andymai/brepkit/compare/v4.0.26...v4.0.27) (2026-09-25)


### Bug Fixes

* **io:** write and read a solid's cavities through STEP ([#1769](https://github.com/andymai/brepkit/issues/1769)) ([a634bb7](https://github.com/andymai/brepkit/commit/a634bb76009b0c7960cc826a9706bf6b700ee666))

## [4.0.26](https://github.com/andymai/brepkit/compare/v4.0.25...v4.0.26) (2026-09-25)


### Bug Fixes

* **operations:** measure a hyperbola-trimmed cone wall exactly ([#1764](https://github.com/andymai/brepkit/issues/1764)) ([04aa563](https://github.com/andymai/brepkit/commit/04aa56356eb8d9e6fe41a6b7872be544ec45f2d8))

## [4.0.25](https://github.com/andymai/brepkit/compare/v4.0.24...v4.0.25) (2026-09-25)


### Bug Fixes

* **operations:** mesh a reversed sphere cap over its own side ([#1763](https://github.com/andymai/brepkit/issues/1763)) ([c35b839](https://github.com/andymai/brepkit/commit/c35b839d1d8b6129a0c35466dd950ff133d76608))

## [4.0.24](https://github.com/andymai/brepkit/compare/v4.0.23...v4.0.24) (2026-09-25)


### Bug Fixes

* **operations:** keep a ball's box-corner pocket and the box-sphere octant exact ([#1760](https://github.com/andymai/brepkit/issues/1760)) ([8f045bf](https://github.com/andymai/brepkit/commit/8f045bf6b509ac0550b70577a1aeedfec7d83ed9))

## [4.0.23](https://github.com/andymai/brepkit/compare/v4.0.22...v4.0.23) (2026-09-25)


### Bug Fixes

* **operations:** mesh a trimmed torus face over the face, not its box ([#1759](https://github.com/andymai/brepkit/issues/1759)) ([5e7875c](https://github.com/andymai/brepkit/commit/5e7875c19acf3432e6438cf6719488e55791cf69))

## [4.0.22](https://github.com/andymai/brepkit/compare/v4.0.21...v4.0.22) (2026-09-25)


### Bug Fixes

* **operations:** measure and mesh a sphere face that a box or rod trims ([#1757](https://github.com/andymai/brepkit/issues/1757)) ([c824c8c](https://github.com/andymai/brepkit/commit/c824c8c43549601d95cb10ed520f604febdf0347))

## [4.0.21](https://github.com/andymai/brepkit/compare/v4.0.20...v4.0.21) (2026-09-25)


### Bug Fixes

* **algo:** cut a cone with a plane parallel to its axis ([#1755](https://github.com/andymai/brepkit/issues/1755)) ([a3cddb1](https://github.com/andymai/brepkit/commit/a3cddb10c2ea591ef4380d167942bbaacb70a8ed))

## [4.0.20](https://github.com/andymai/brepkit/compare/v4.0.19...v4.0.20) (2026-09-25)


### Bug Fixes

* **algo:** build both bands when a box cuts a torus around its tube ([#1753](https://github.com/andymai/brepkit/issues/1753)) ([91040fb](https://github.com/andymai/brepkit/commit/91040fb81d8d22a4e1ce0b98da8f94c14ee5d94a))

## [4.0.19](https://github.com/andymai/brepkit/compare/v4.0.18...v4.0.19) (2026-09-25)


### Bug Fixes

* **algo:** cut a torus with a cube over its side ([#1751](https://github.com/andymai/brepkit/issues/1751)) ([159559c](https://github.com/andymai/brepkit/commit/159559ccc6e0e6471aee2c90cd8827aeac887d9f))

## [4.0.18](https://github.com/andymai/brepkit/compare/v4.0.17...v4.0.18) (2026-09-24)


### Bug Fixes

* **algo:** meet a torus with a coaxial ball or rod in exact circles ([#1748](https://github.com/andymai/brepkit/issues/1748)) ([42e7916](https://github.com/andymai/brepkit/commit/42e7916d8a441c86d04795c8834b773543ce6ac1))

## [4.0.17](https://github.com/andymai/brepkit/compare/v4.0.16...v4.0.17) (2026-09-24)


### Bug Fixes

* **algo:** cut a torus with a plane across or through its axis, keeping either side ([#1746](https://github.com/andymai/brepkit/issues/1746)) ([bc2b8d7](https://github.com/andymai/brepkit/commit/bc2b8d718bf2806230de5ef32a057f2223b0d4b7))

## [4.0.16](https://github.com/andymai/brepkit/compare/v4.0.15...v4.0.16) (2026-09-24)


### Bug Fixes

* **algo:** cut a ball with a plane clear of its equator, keeping either side, and measure it exactly ([#1742](https://github.com/andymai/brepkit/issues/1742)) ([be8ac29](https://github.com/andymai/brepkit/commit/be8ac296fd860d410d688a9cdfb000f4b40bb515))

## [4.0.15](https://github.com/andymai/brepkit/compare/v4.0.14...v4.0.15) (2026-09-24)


### Bug Fixes

* **algo:** cut a tube with an oblique plane, carving both ellipses from the plane face ([#1740](https://github.com/andymai/brepkit/issues/1740)) ([4ad473b](https://github.com/andymai/brepkit/commit/4ad473b090071004313448bdad98f7153ab1a653))

## [4.0.14](https://github.com/andymai/brepkit/compare/v4.0.13...v4.0.14) (2026-09-24)


### Bug Fixes

* **algo:** halve a rod through its seam, both ways ([#1730](https://github.com/andymai/brepkit/issues/1730)) ([f53d8b4](https://github.com/andymai/brepkit/commit/f53d8b419eeeab68a2a830cc1093b99289c3de6c))

## [4.0.13](https://github.com/andymai/brepkit/compare/v4.0.12...v4.0.13) (2026-09-24)


### Bug Fixes

* **algo:** cut a cone with a plane across its wall, level or tilted, keeping either side ([#1736](https://github.com/andymai/brepkit/issues/1736)) ([a1dda4b](https://github.com/andymai/brepkit/commit/a1dda4be86e35682568d53692abde35e50e3f776))

## [4.0.12](https://github.com/andymai/brepkit/compare/v4.0.11...v4.0.12) (2026-09-24)


### Bug Fixes

* **algo:** cut a rod with an oblique plane in any direction, and measure and mesh it exactly ([#1734](https://github.com/andymai/brepkit/issues/1734)) ([ca673e2](https://github.com/andymai/brepkit/commit/ca673e295ddb1e645ca0a1b0e3ff8ffabb60bb40))

## [4.0.11](https://github.com/andymai/brepkit/compare/v4.0.10...v4.0.11) (2026-09-24)


### Bug Fixes

* **check:** classify points against every shell, so a cavity reads outside ([#1732](https://github.com/andymai/brepkit/issues/1732)) ([52543c4](https://github.com/andymai/brepkit/commit/52543c4f219dffa8e596fea118f558b91d5e3dc4))

## [4.0.10](https://github.com/andymai/brepkit/compare/v4.0.9...v4.0.10) (2026-09-24)


### Bug Fixes

* **operations:** measure rods cut along their axis exactly, and planar faces bounded by arcs ([#1727](https://github.com/andymai/brepkit/issues/1727)) ([0b7bed6](https://github.com/andymai/brepkit/commit/0b7bed689b82a1dea8d0a798a168ff134ed5a9bf))

## [4.0.9](https://github.com/andymai/brepkit/compare/v4.0.8...v4.0.9) (2026-09-24)


### Bug Fixes

* **operations:** mesh a pointed cone as a fan over its shared rim samples ([#1723](https://github.com/andymai/brepkit/issues/1723)) ([bfcf685](https://github.com/andymai/brepkit/commit/bfcf68559bf059673f69f78fbe19d60c162dff09))

## [4.0.8](https://github.com/andymai/brepkit/compare/v4.0.7...v4.0.8) (2026-09-24)


### Bug Fixes

* **operations:** chamfer a round rim between a flat cap and a cylinder or cone wall ([#1722](https://github.com/andymai/brepkit/issues/1722)) ([bfccfb1](https://github.com/andymai/brepkit/commit/bfccfb153951c78e3d6e38d76b8051e7fc16874f))

## [4.0.7](https://github.com/andymai/brepkit/compare/v4.0.6...v4.0.7) (2026-09-24)


### Bug Fixes

* **operations:** validate solids with cavities, one Euler term and one connected check per shell ([#1726](https://github.com/andymai/brepkit/issues/1726)) ([d3a23a2](https://github.com/andymai/brepkit/commit/d3a23a21f417f4d3f4fee91d15499d701d896c37))

## [4.0.6](https://github.com/andymai/brepkit/compare/v4.0.5...v4.0.6) (2026-09-24)


### Bug Fixes

* **io:** honour an EDGE_CURVE's same_sense flag when reading STEP ([#1724](https://github.com/andymai/brepkit/issues/1724)) ([a1e2c71](https://github.com/andymai/brepkit/commit/a1e2c7141791dff8ad9bd9ce3f11e64f3afbb1ac))

## [4.0.5](https://github.com/andymai/brepkit/compare/v4.0.4...v4.0.5) (2026-09-24)


### Bug Fixes

* **operations:** mesh a trimmed NURBS face within its trim, and subtract a sphere face's holes from its area ([#1720](https://github.com/andymai/brepkit/issues/1720)) ([795deed](https://github.com/andymai/brepkit/commit/795deed5264c14e2fa8fa62b55e4487a58723704))

## [4.0.4](https://github.com/andymai/brepkit/compare/v4.0.3...v4.0.4) (2026-09-24)


### Bug Fixes

* **algo:** drill a ball and a ring, and pocket a pointed cone ([#1719](https://github.com/andymai/brepkit/issues/1719)) ([faf833a](https://github.com/andymai/brepkit/commit/faf833a10aa029b2dd87e4b25ca6562ded80355d))

## [4.0.3](https://github.com/andymai/brepkit/compare/v4.0.2...v4.0.3) (2026-09-24)


### Bug Fixes

* **algo:** cut a round bore through a rod's wall, across its seam or clear of it ([#1716](https://github.com/andymai/brepkit/issues/1716)) ([1b917a5](https://github.com/andymai/brepkit/commit/1b917a5ee94424e8d25243732ced22ba80679689))

## [4.0.2](https://github.com/andymai/brepkit/compare/v4.0.1...v4.0.2) (2026-09-24)


### Bug Fixes

* **heal:** convert faces and closed conics exactly, and mesh converted NURBS faces ([#1713](https://github.com/andymai/brepkit/issues/1713)) ([3055205](https://github.com/andymai/brepkit/commit/305520547a9d731fe9b3d8980d550aeebb9853b5))

## [4.0.1](https://github.com/andymai/brepkit/compare/v4.0.0...v4.0.1) (2026-09-24)


### Bug Fixes

* **operations:** build sweep_smooth's rails as curves shared by its faces ([#1714](https://github.com/andymai/brepkit/issues/1714)) ([97a482e](https://github.com/andymai/brepkit/commit/97a482eecbb551871f6d78706d8b5ca417bfce5f))

## [4.0.0](https://github.com/andymai/brepkit/compare/v3.6.1...v4.0.0) (2026-09-24)


### ⚠ BREAKING CHANGES

* brepkit 3.0.0 and later are licensed AGPL-3.0-only with a commercial option; versions through 2.129.x remain MIT OR Apache-2.0.

### Features

* **algo:** march quadric x NURBS face pairs into real sections ([#1596](https://github.com/andymai/brepkit/issues/1596)) ([80135e6](https://github.com/andymai/brepkit/commit/80135e6eb4a7accf3acf97063e1935f702140cc5))
* **blend:** complete corrected fillet cutover ([#1631](https://github.com/andymai/brepkit/issues/1631)) ([a7ba558](https://github.com/andymai/brepkit/commit/a7ba558dc6681acf8f70e4a586e8887a7a0db544))
* N-way GFA fuse — 3.9x faster kumiko compound_cut ([#1202](https://github.com/andymai/brepkit/issues/1202)) ([679f9de](https://github.com/andymai/brepkit/commit/679f9de5bb58bf42cdafa872eb90e6065829471a))
* **operations:** analytic sweep along closed planar line/arc spines ([#1427](https://github.com/andymai/brepkit/issues/1427)) ([1d8c4ad](https://github.com/andymai/brepkit/commit/1d8c4adb0d7d5042c827d6d77de16a237c1fda66))
* **operations:** draft planar faces by turning their planes ([#1703](https://github.com/andymai/brepkit/issues/1703)) ([59afa95](https://github.com/andymai/brepkit/commit/59afa9538df77d2153437f78aac5afcdd2a3034c))
* **operations:** expose shell orientation consistency in solid validation ([#1365](https://github.com/andymai/brepkit/issues/1365)) ([fa06b86](https://github.com/andymai/brepkit/commit/fa06b860b55a4d28f24c8c25c2ce23600b869b6f))
* **operations:** make assemblies stable ([#1692](https://github.com/andymai/brepkit/issues/1692)) ([b48f771](https://github.com/andymai/brepkit/commit/b48f771e714823111ed2b879f40bb4f3662157fb))
* **operations:** mesh-fallback counter and simplify-honoring boolean bindings ([#1450](https://github.com/andymai/brepkit/issues/1450)) ([62b4719](https://github.com/andymai/brepkit/commit/62b471918280eff4206e1f886e11cef4e0d8fef3))
* relicense under AGPL-3.0-only with commercial licensing option ([#1416](https://github.com/andymai/brepkit/issues/1416)) ([bd7d1ba](https://github.com/andymai/brepkit/commit/bd7d1ba7de6b88a5e997e5281e00a96be30f597f))


### Bug Fixes

* **algo:** a section loop enclosed by another loop is a hole of the enclosing disc ([#1661](https://github.com/andymai/brepkit/issues/1661)) ([e8db9ac](https://github.com/andymai/brepkit/commit/e8db9ac427c77247e33a6a4adf0fe4280d5b6d8b))
* **algo:** a section loop that encloses a face's hole takes that hole into its disc ([#1659](https://github.com/andymai/brepkit/issues/1659)) ([b4ee691](https://github.com/andymai/brepkit/commit/b4ee6913a693670cf519d311b1e06742b54af543))
* **algo:** analytic torus arm for the ray-cast classifier ([#1300](https://github.com/andymai/brepkit/issues/1300)) ([8c0c530](https://github.com/andymai/brepkit/commit/8c0c530a74b248fc1d1623601c20be584576b5af))
* **algo:** assemble the label-tab attach fuse analytically ([#1194](https://github.com/andymai/brepkit/issues/1194)) ([c775c0e](https://github.com/andymai/brepkit/commit/c775c0e6bddf6a8d03127c6de0278dc0a117f4db))
* **algo:** classify plane split loops on arc-true via-frame polygons ([#1394](https://github.com/andymai/brepkit/issues/1394)) ([f530e58](https://github.com/andymai/brepkit/commit/f530e58f187f7c9720c37910b52c44a95ca2e4bc))
* **algo:** classify thin coincident-band ring by absolute-nudge probe ([#1209](https://github.com/andymai/brepkit/issues/1209)) ([0e09413](https://github.com/andymai/brepkit/commit/0e09413d5e3f4c8e7c037fbee66bff32cb88ba90))
* **algo:** clip a holed face's section to the true arc, not its chord ([#1510](https://github.com/andymai/brepkit/issues/1510)) ([#1514](https://github.com/andymai/brepkit/issues/1514)) ([12f85f6](https://github.com/andymai/brepkit/commit/12f85f6ca8a328ef097c2e3b667cd32341f36c35))
* **algo:** clip coplanar sections against arcs, not their chords ([#1671](https://github.com/andymai/brepkit/issues/1671)) ([c7efdce](https://github.com/andymai/brepkit/commit/c7efdce04d9efb0662960f077f7e214ed2c205ed))
* **algo:** clip sections to true NURBS boundary arcs, perf-safe ([#1343](https://github.com/andymai/brepkit/issues/1343)) ([c465e90](https://github.com/andymai/brepkit/commit/c465e90c3031587cb43af77435a1763f0b53f2ff))
* **algo:** clip straight FF sections to the mutual AABB exactly ([#1224](https://github.com/andymai/brepkit/issues/1224)) ([84e445b](https://github.com/andymai/brepkit/commit/84e445b236c5f1e7868d89666b5de85546eb16e2))
* **algo:** close hole-dangling fence loops and weave them into the hole ([#1563](https://github.com/andymai/brepkit/issues/1563)) ([71951c6](https://github.com/andymai/brepkit/commit/71951c6f51b6c6354af09d078dc4b0e0a0cbcfd4))
* **algo:** close marched-section junction gaps and split non-periodic no-seam quads ([#1599](https://github.com/andymai/brepkit/issues/1599)) ([5687f33](https://github.com/andymai/brepkit/commit/5687f3303b2606b6e1b6f6354194a66acdc78e33))
* **algo:** close the 2-tangency quadric-box fuse (parallel half-arc sections) ([#1257](https://github.com/andymai/brepkit/issues/1257)) ([b468fcc](https://github.com/andymai/brepkit/commit/b468fccdc7183549c5ea22d228531b27f85bc365))
* **algo:** close the 4x4 base fuse — pocket-mouth islands and group demotion ([#1581](https://github.com/andymai/brepkit/issues/1581)) ([8d096cc](https://github.com/andymai/brepkit/commit/8d096cc0f96529c8c9a1b15d7b877c447b4374b5))
* **algo:** close the circle-outside cone∪box fuse (winding-chain band splitting) ([#1259](https://github.com/andymai/brepkit/issues/1259)) ([4ac422d](https://github.com/andymai/brepkit/commit/4ac422d81e44bbdeeeaca8a8e17bdf4bc32a689f))
* **algo:** close the kumiko lattice band fuse ([#1302](https://github.com/andymai/brepkit/issues/1302)) ([719585c](https://github.com/andymai/brepkit/commit/719585c9264f20c3aa3262f5934a496c215ef0e0))
* **algo:** close the quadric-box inscribed-rim fuse (4-tangency cone/cylinder ∪ box) ([#1254](https://github.com/andymai/brepkit/issues/1254)) ([20f2d44](https://github.com/andymai/brepkit/commit/20f2d447ce432855bc772619fb48fe105fc07d1a))
* **algo:** close the spacer foot fuse — hole probes, in-hole sections, orientation vote ([#1578](https://github.com/andymai/brepkit/issues/1578)) ([9d47b18](https://github.com/andymai/brepkit/commit/9d47b189ef1a23d776c48678e23adc84d068ca6b))
* **algo:** co-register interior junction UVs after T-splits ([#1609](https://github.com/andymai/brepkit/issues/1609)) ([c78629e](https://github.com/andymai/brepkit/commit/c78629e4beb00a9c9499f69b1114342689efdb0d))
* **algo:** co-register section UVs with the boundary graph on curved faces ([#1603](https://github.com/andymai/brepkit/issues/1603)) ([de911f8](https://github.com/andymai/brepkit/commit/de911f8bd753296ab2846e421ca77fb0f3b900dd))
* **algo:** coaxial same-domain pairs take their orientation from the surface normal ([#1657](https://github.com/andymai/brepkit/issues/1657)) ([5dedd02](https://github.com/andymai/brepkit/commit/5dedd02feb4350bbb5f07f078d0bea6e820bfc91))
* **algo:** compare closed-curve directions by tangent, not parameter frame ([#1550](https://github.com/andymai/brepkit/issues/1550)) ([911e887](https://github.com/andymai/brepkit/commit/911e8877e55785d758a65d74604aca8790cbd6ac))
* **algo:** cross a band's rim arcs when trimming a faceted-ramp section ([#1534](https://github.com/andymai/brepkit/issues/1534)) ([4970aa9](https://github.com/andymai/brepkit/commit/4970aa9fbfcc76b8f2990443d483c2cb6a6dde70))
* **algo:** cut a cylinder band at the ring sections, not only at the notch ([#1530](https://github.com/andymai/brepkit/issues/1530)) ([76eb71f](https://github.com/andymai/brepkit/commit/76eb71f75bd77592b876463b596ab052e5e3bac3))
* **algo:** cut a pin bore through a knuckle fused to an on-axis bracket exactly ([#1667](https://github.com/andymai/brepkit/issues/1667)) ([9d165fb](https://github.com/andymai/brepkit/commit/9d165fb14d12da1fcd2f065f1fe0d7d900dc9fe3))
* **algo:** DCEL rescue for non-periodic band grand tours ([#1453](https://github.com/andymai/brepkit/issues/1453)) ([53536cc](https://github.com/andymai/brepkit/commit/53536cc61751b378e454fde67d131ef86e550b89))
* **algo:** decide closed-edge winding by curve direction, not convention ([#1548](https://github.com/andymai/brepkit/issues/1548)) ([c1702d0](https://github.com/andymai/brepkit/commit/c1702d0f9fcac695aaee677eb2b006857a9def47))
* **algo:** emit ellipse section arcs in sub-π spans ([#1262](https://github.com/andymai/brepkit/issues/1262)) ([f427b46](https://github.com/andymai/brepkit/commit/f427b46a84afb97eba9181484024fe1a2aefd2bc))
* **algo:** exact polygon clip for plane-plane lines in the FF prefilter ([#1267](https://github.com/andymai/brepkit/issues/1267)) ([c9847a4](https://github.com/andymai/brepkit/commit/c9847a44e968a0c0d751c4c4502502d490b0f871))
* **algo:** expand NURBS boundary images so coaxial revolve cuts split ([#1352](https://github.com/andymai/brepkit/issues/1352)) ([6e2a55d](https://github.com/andymai/brepkit/commit/6e2a55d316bb0e880c8755a7fd35f00e2cf1a915))
* **algo:** fall back to the chord when a pcurve is stale at a welded junction ([#1616](https://github.com/andymai/brepkit/issues/1616)) ([34dc759](https://github.com/andymai/brepkit/commit/34dc75931f8c34aa189248df094cb89bb1e2e363))
* **algo:** fuse a barrel whose axis lies on a bracket's edge exactly ([#1666](https://github.com/andymai/brepkit/issues/1666)) ([ebf46ea](https://github.com/andymai/brepkit/commit/ebf46ea2e0ee93ef76e432821908eec6a1026380))
* **algo:** gate split-hole attachment on area dominance ([#1544](https://github.com/andymai/brepkit/issues/1544)) ([6ab89b6](https://github.com/andymai/brepkit/commit/6ab89b669d01e354e3647c1d203a84eb48485ecd))
* **algo:** junction-gated bands for T-splits on marched sections ([#1606](https://github.com/andymai/brepkit/issues/1606)) ([fd4fa9e](https://github.com/andymai/brepkit/commit/fd4fa9e9877bd4936228d2753ecef3c656d66e50))
* **algo:** keep exact operand geometry through arrangement emission and welds ([#1277](https://github.com/andymai/brepkit/issues/1277)) ([dd152bd](https://github.com/andymai/brepkit/commit/dd152bd6f057cb18408dcab24e924b9ef840cb86))
* **algo:** keep pinch-shim faces through within-rank same-domain dedup ([#1463](https://github.com/andymai/brepkit/issues/1463)) ([2d50f28](https://github.com/andymai/brepkit/commit/2d50f281cb6e12a2eb22cb8eef4bc5bf79e017d7))
* **algo:** line splits return the foot; pin the weld-band contract ([#1272](https://github.com/andymai/brepkit/issues/1272)) ([56de1ee](https://github.com/andymai/brepkit/commit/56de1ee7e9bf3d716167d77e1e71300bd33f95b6))
* **algo:** nest contained free loops as holes in the synthesized cap ([#1552](https://github.com/andymai/brepkit/issues/1552)) ([ad1afac](https://github.com/andymai/brepkit/commit/ad1afac3c86faa078559a63773dddb46232ee16c))
* **algo:** orient split-edge images by endpoint chaining ([#1546](https://github.com/andymai/brepkit/issues/1546)) ([22230d0](https://github.com/andymai/brepkit/commit/22230d0c21a3e6a604e29d9cfd1e50762e947b61))
* **algo:** peel pendant sections in deterministic order ([#1432](https://github.com/andymai/brepkit/issues/1432)) ([364d556](https://github.com/andymai/brepkit/commit/364d5569f5d818f52c358706e9d9279857b46067))
* **algo:** prefer deeper interior samples on plane faces ([#1189](https://github.com/andymai/brepkit/issues/1189)) ([03c0a9a](https://github.com/andymai/brepkit/commit/03c0a9aa9559b7714d82eade829cf39f825264c7))
* **algo:** re-cast grazed cardinal rays when clean rays unanimously disagree ([#1357](https://github.com/andymai/brepkit/issues/1357)) ([2f10967](https://github.com/andymai/brepkit/commit/2f1096716e683ce949b74fe5f5066702ff3e0407))
* **algo:** re-sample a sub-face classified on the opposing boundary; mesh pinched loops ([#1663](https://github.com/andymai/brepkit/issues/1663)) ([6e2bcfc](https://github.com/andymai/brepkit/commit/6e2bcfc182a48b54495dc1d3803f515510656bed))
* **algo:** sample boundary arcs natively in the same-domain detector ([#1675](https://github.com/andymai/brepkit/issues/1675)) ([15008bf](https://github.com/andymai/brepkit/commit/15008bf7e4fbb3f888f99cb9476097a7d0517ddf))
* **algo:** skip open-curve windowing on fragmented curve populations ([#1571](https://github.com/andymai/brepkit/issues/1571)) ([0e1cbc1](https://github.com/andymai/brepkit/commit/0e1cbc19f51bc958cfb5243e9526a4324f734124))
* **algo:** span a rim arc the way the kernel defines it, not the short way ([#1540](https://github.com/andymai/brepkit/issues/1540)) ([ed8dfc7](https://github.com/andymai/brepkit/commit/ed8dfc798866b462ecba9587d4cc078674cbaa39))
* **algo:** split hole-riding section windows at collinear-overlap ends ([#1587](https://github.com/andymai/brepkit/issues/1587)) ([f40d062](https://github.com/andymai/brepkit/commit/f40d062270b4557c9430a253ae13292faa3ad908))
* **algo:** test circular holes analytically in the ray-cast classifier ([#1567](https://github.com/andymai/brepkit/issues/1567)) ([d2b84cf](https://github.com/andymai/brepkit/commit/d2b84cf6133eb5c46ea74a202dca9369923c144d))
* **algo:** unify cross-solver junction anchors in the kumiko lattice fuse ([#1284](https://github.com/andymai/brepkit/issues/1284)) ([0a7837e](https://github.com/andymai/brepkit/commit/0a7837ecf8b7ab73f046df5aa7fe3a38fa53679a))
* **algo:** unwrap a periodic band's rim pieces past the surface seam by continuity ([#1669](https://github.com/andymai/brepkit/issues/1669)) ([23ba86b](https://github.com/andymai/brepkit/commit/23ba86b9204c17485873a4d159daac3dedaa48d7))
* **algo:** weld wire vertices across faces at the marched-drift band ([#1612](https://github.com/andymai/brepkit/issues/1612)) ([feb8ef2](https://github.com/andymai/brepkit/commit/feb8ef272f52a524c20f9ef987d2a2832ad7979b))
* **algo:** weld-scale boundary anchoring for line splits ([#1270](https://github.com/andymai/brepkit/issues/1270)) ([5fbb836](https://github.com/andymai/brepkit/commit/5fbb83612b5fc714fe9c3aa1399f20d95888a724))
* **algo:** window boundary arc crossings on the native arc and trim riding sections ([#1677](https://github.com/andymai/brepkit/issues/1677)) ([943bbb7](https://github.com/andymai/brepkit/commit/943bbb707ecd32ec73f0188c05fb5af1891293e5))
* **algo:** window open marched sections between non-plane faces ([#1559](https://github.com/andymai/brepkit/issues/1559)) ([c514e33](https://github.com/andymai/brepkit/commit/c514e332f87367f61a0fbc22d316aa8522186efa))
* **algo:** within-rank SD dedup must not drop a cross-shell coincident face ([#1360](https://github.com/andymai/brepkit/issues/1360)) ([5997727](https://github.com/andymai/brepkit/commit/599772784bc20583ba974282c7f2c807b12d1fbc))
* **blend:** bound the trimmer's split guard by the coarse scan's step length ([#1680](https://github.com/andymai/brepkit/issues/1680)) ([6db7629](https://github.com/andymai/brepkit/commit/6db7629b525ec25bc1ce3145698c160b13fcca5d))
* **blend:** build the sharp-mitered corner for equal-radius adjacent fillets ([#1687](https://github.com/andymai/brepkit/issues/1687)) ([b2e3eae](https://github.com/andymai/brepkit/commit/b2e3eaeec1dcb09ec97c682976bda95caba6a172))
* **blend:** classify trihedral junctions before asserting the setback radius ([#1682](https://github.com/andymai/brepkit/issues/1682)) ([839a9e6](https://github.com/andymai/brepkit/commit/839a9e6af3eb355465047435e281fee3bddba7c7))
* **blend:** close chamfered edges' ends and orient concave chamfers ([#1710](https://github.com/andymai/brepkit/issues/1710)) ([03b7377](https://github.com/andymai/brepkit/commit/03b737757df59d25d016057fd6e72ee85bb5bb8f))
* **blend:** close the closed-rim and mixed-radius fillet classes (scoop repro 56 → 0 free) ([#1460](https://github.com/andymai/brepkit/issues/1460)) ([a128062](https://github.com/andymai/brepkit/commit/a1280628498e1f9147b93004cbc438771e3bf7cc))
* **blend:** close the fillet junction lens and pinch classes (grouped-scoop cases 2+3) ([#1465](https://github.com/andymai/brepkit/issues/1465)) ([b74c9ac](https://github.com/andymai/brepkit/commit/b74c9ac8b168bdc5eedf03d428755e19aa05eda8))
* **blend:** emit orientation-consistent faces from the v2 fillet ([#1466](https://github.com/andymai/brepkit/issues/1466)) ([f1b2cd1](https://github.com/andymai/brepkit/commit/f1b2cd143e60b434ac7746441fbfbf0c1abe7de2))
* **blend:** fill concave edges on the correct side of the analytic fillet ([#1319](https://github.com/andymai/brepkit/issues/1319)) ([b0d6ed7](https://github.com/andymai/brepkit/commit/b0d6ed7e8cf11d4cfbb0735a3b651a90a458d0ce))
* **blend:** material-oriented chamfer contacts on concave edges ([#1312](https://github.com/andymai/brepkit/issues/1312)) ([4996331](https://github.com/andymai/brepkit/commit/499633177f707feec95bc0b4fd8aba1409a1238e))
* **blend:** notch end caps with the fillet end cross-section arcs ([#1309](https://github.com/andymai/brepkit/issues/1309)) ([453a7be](https://github.com/andymai/brepkit/commit/453a7be9cd63a2f1e238f9a6c598eb0cfe98eed1))
* **blend:** notch untouched caps and seed the orientation repair at prism corners ([#1654](https://github.com/andymai/brepkit/issues/1654)) ([b156f47](https://github.com/andymai/brepkit/commit/b156f47e6e5b989f401038c95c1b947d8ff61f6e))
* **blend:** reuse trimmer contact edges in the v2 blend face ([#1305](https://github.com/andymai/brepkit/issues/1305)) ([cc34788](https://github.com/andymai/brepkit/commit/cc34788f0911cedf3d06ca1b8c528aedeaa0a75e))
* **blend:** stop sharp-cornered fillets emitting twin edges ([#1650](https://github.com/andymai/brepkit/issues/1650)) ([f90645f](https://github.com/andymai/brepkit/commit/f90645f913a222d8acc6b42c49e3a8b745697508))
* **blend:** thread chamfer trims into shared contact edges ([#1307](https://github.com/andymai/brepkit/issues/1307)) ([243db8f](https://github.com/andymai/brepkit/commit/243db8fa884945fc15ae27beee20b3414e1d3b2e))
* **blend:** trimmer and corner hardening from the closed-rim scoop repro ([#1457](https://github.com/andymai/brepkit/issues/1457)) ([65096a2](https://github.com/andymai/brepkit/commit/65096a212634b11c24fa8133b0cd6d353247cf87))
* **blend:** use the material wedge half-angle in the analytic plane fillet ([#1321](https://github.com/andymai/brepkit/issues/1321)) ([b516ed4](https://github.com/andymai/brepkit/commit/b516ed4381ba9cf010e946119bb5d0f3fd7b6bfe))
* **check:** count a ray hit in a face hole as no crossing ([#1526](https://github.com/andymai/brepkit/issues/1526)) ([fce8068](https://github.com/andymai/brepkit/commit/fce80681d6c525ef817e24e85bce5fe0925c3611))
* **check:** planar fan triangulation uses signed areas ([#1385](https://github.com/andymai/brepkit/issues/1385)) ([76e5054](https://github.com/andymai/brepkit/commit/76e505450d70c549d23a78e008377ef63dde6a47))
* cut windows through cylinder and cone walls ([#1693](https://github.com/andymai/brepkit/issues/1693)) ([f41d00f](https://github.com/andymai/brepkit/commit/f41d00fdba44ee3346ce83cbc091592d5f9d2d04))
* **io:** pin the [#1510](https://github.com/andymai/brepkit/issues/1510) label-bracket fuse repro and the probes that found it ([#1512](https://github.com/andymai/brepkit/issues/1512)) ([c59f0db](https://github.com/andymai/brepkit/commit/c59f0db16d8a5ea053639c26cc187676b5284d54))
* **io:** preserve rational B-spline weights in STEP and read ELLIPSE placement axes ([#1683](https://github.com/andymai/brepkit/issues/1683)) ([be55b71](https://github.com/andymai/brepkit/commit/be55b711169e967b44d0d912349ce1c60aebfb21))
* **io:** re-ground the mixed-socket attribution on the directed half-edge oracle ([#1402](https://github.com/andymai/brepkit/issues/1402)) ([e7e1ff1](https://github.com/andymai/brepkit/commit/e7e1ff115dfbd6d96587c79f69b06c175beb07c0))
* **math:** bound CDT constraint recovery so a runaway cannot abort the kernel ([#1520](https://github.com/andymai/brepkit/issues/1520)) ([87407b9](https://github.com/andymai/brepkit/commit/87407b90f4da5643efde37dba588ba7a3edabb73))
* **math:** CDT edge recovery must not claim success without the edge ([#1362](https://github.com/andymai/brepkit/issues/1362)) ([a878bad](https://github.com/andymai/brepkit/commit/a878bad644b2ce18b95247cb414ed2d9fd94ad5f))
* **math:** chain plane-NURBS grid crossings by cell connectivity ([#1601](https://github.com/andymai/brepkit/issues/1601)) ([61d2a4e](https://github.com/andymai/brepkit/commit/61d2a4e843c7f46567c34f62486d5108066ee058))
* **math:** exact radical-plane section for offset parallel equal-angle cones ([#1573](https://github.com/andymai/brepkit/issues/1573)) ([8ebd333](https://github.com/andymai/brepkit/commit/8ebd333302a3a805eb1205534a7243dbbac43712))
* **math:** extend plane-cone section chains to the v_max boundary ([#1379](https://github.com/andymai/brepkit/issues/1379)) ([c6dbc14](https://github.com/andymai/brepkit/commit/c6dbc14af736f9493acd81edd21798fad5cbaf47))
* **math:** guard CDT constrained-crossing split against welded intersection vertices ([#1391](https://github.com/andymai/brepkit/issues/1391)) ([4c72b07](https://github.com/andymai/brepkit/commit/4c72b0742d10f0b78950598678df2c52cbc51359))
* **measure:** bound trimmed cylinder and cone faces by their edges ([#1641](https://github.com/andymai/brepkit/issues/1641)) ([c011ff4](https://github.com/andymai/brepkit/commit/c011ff4b8046d285b116172281b35d59735f8bf7))
* **measure:** count cavity shells in volume, area and centre of mass ([#1541](https://github.com/andymai/brepkit/issues/1541)) ([5ffdb4a](https://github.com/andymai/brepkit/commit/5ffdb4a1a30de2903f6b4c2ea4ff2c4bfc08c022))
* **operations:** accept multi-region booleans with rotated or ring pieces ([#1239](https://github.com/andymai/brepkit/issues/1239)) ([c35c99a](https://github.com/andymai/brepkit/commit/c35c99af840ef7d341fea37e217d1a6b768feb31))
* **operations:** analytic revolve rim senses must account for face reversal ([#1367](https://github.com/andymai/brepkit/issues/1367)) ([53c9063](https://github.com/andymai/brepkit/commit/53c90631d4d2544bf9a8dcc4de023c97ad18e766))
* **operations:** assemble the shell rim from sorted boundary edges ([#1434](https://github.com/andymai/brepkit/issues/1434)) ([1799017](https://github.com/andymai/brepkit/commit/17990172da7e41f3beb47bb560f62145a79401e5))
* **operations:** bail compound_cut batching on fallback-tainted cluster fuses ([#1495](https://github.com/andymai/brepkit/issues/1495)) ([e78d905](https://github.com/andymai/brepkit/commit/e78d905cd85cd07b640d90fab8d65aef06a24c73))
* **operations:** centralize the sphere-patch plane thresholds on kernel tolerance ([#1410](https://github.com/andymai/brepkit/issues/1410)) ([43e597f](https://github.com/andymai/brepkit/commit/43e597f74d98c894bb1bd23f1cf2ed972484c5dd))
* **operations:** close loft_smooth's shell on shared curved rails ([#1700](https://github.com/andymai/brepkit/issues/1700)) ([6c5acc0](https://github.com/andymai/brepkit/commit/6c5acc03fa3754561fe3a1e0c2a3f246530c9e96))
* **operations:** close the orientation-emission campaign; check_orientation defaults on ([#1377](https://github.com/andymai/brepkit/issues/1377)) ([15fadd5](https://github.com/andymai/brepkit/commit/15fadd58d8812b4051e3282cc3678e6451960494))
* **operations:** collapse a shell fillet the thickness swallows to a sharp corner ([#1243](https://github.com/andymai/brepkit/issues/1243)) ([dea642f](https://github.com/andymai/brepkit/commit/dea642fb745a6825864310919607c38905705e9c))
* **operations:** correct the box-sphere octant shortcut and sphere-patch classification ([#1408](https://github.com/andymai/brepkit/issues/1408)) ([3159636](https://github.com/andymai/brepkit/commit/31596366768a20043498fd985459a5dd82617c1d))
* **operations:** correct the shell cavity face senses end to end ([#1435](https://github.com/andymai/brepkit/issues/1435)) ([ea8204f](https://github.com/andymai/brepkit/commit/ea8204fab9144bf046fb23190fbc3ec024c54394))
* **operations:** cover constraint-recovery Steiner vertices in the CDT lift ([#1489](https://github.com/andymai/brepkit/issues/1489)) ([5358552](https://github.com/andymai/brepkit/commit/5358552b7067cd021603972e8e3c9e94b1121149))
* **operations:** drop sub-resolution polygons in mixed boolean assembly ([#1423](https://github.com/andymai/brepkit/issues/1423)) ([56da284](https://github.com/andymai/brepkit/commit/56da2846891ccf3bcb45eb9ad8201a37e91c8579))
* **operations:** emit the exact bilinear patch for twisted sweep quads ([#1594](https://github.com/andymai/brepkit/issues/1594)) ([64f54f8](https://github.com/andymai/brepkit/commit/64f54f8fa049ab81960910cdc82dcc63f217d7fb))
* **operations:** exact miter sweep via domain-correct frames and a shared bisector ring ([#1448](https://github.com/andymai/brepkit/issues/1448)) ([6cc0ab0](https://github.com/andymai/brepkit/commit/6cc0ab09e147c16ca55f1240e9b70df37fbc8261))
* **operations:** extrude side wires must match cap traversal senses ([#1371](https://github.com/andymai/brepkit/issues/1371)) ([fa78e5f](https://github.com/andymai/brepkit/commit/fa78e5f4cc64acd2b71d7b8f6b56d4d4cff37984))
* **operations:** false trivial-containment on thin revolved cutters + untrimmed-arc volume misreads ([#1501](https://github.com/andymai/brepkit/issues/1501)) ([ca8c1ad](https://github.com/andymai/brepkit/commit/ca8c1ad35e406e4510c20a889b63977afb2c360f))
* **operations:** give degenerate-locus points their predecessor's u in the CDT unwrap ([#1475](https://github.com/andymai/brepkit/issues/1475)) ([52fbb88](https://github.com/andymai/brepkit/commit/52fbb886f0c23967f742da34205074c00ef1c3e9))
* **operations:** guard fuse_cluster against empty input ([#1207](https://github.com/andymai/brepkit/issues/1207)) ([4625701](https://github.com/andymai/brepkit/commit/4625701129b132bbeb8f51c8526f12f2e0f2b009))
* **operations:** hard-fail free boundary edges in the strict boolean gate ([#1192](https://github.com/andymai/brepkit/issues/1192)) ([69fd392](https://github.com/andymai/brepkit/commit/69fd392066f6d342ee4b5570ded2ac1ae9f4df0b))
* **operations:** honour the requested chord deflection on trimmed fillet stripes ([#1685](https://github.com/andymai/brepkit/issues/1685)) ([2b6cff6](https://github.com/andymai/brepkit/commit/2b6cff683c84e580d60447f53648d1bbdeba30fe))
* **operations:** integrate planar faces exactly in solid_volume ([#1697](https://github.com/andymai/brepkit/issues/1697)) ([d38e20a](https://github.com/andymai/brepkit/commit/d38e20a7d470cfe462ce70b845a6b644a8e98c87))
* **operations:** keep analytic surface frames under transform ([#1691](https://github.com/andymai/brepkit/issues/1691)) ([bd547fa](https://github.com/andymai/brepkit/commit/bd547fa8fbf4760c54a624ce4cc48093e1089d67))
* **operations:** make the tessellation phase timer a wasm no-op ([#1506](https://github.com/andymai/brepkit/issues/1506)) ([b04e0bf](https://github.com/andymai/brepkit/commit/b04e0bfda9725b52fe81064fffe5263e83343d9c))
* **operations:** map pipe sampling into the path's domain ([#1483](https://github.com/andymai/brepkit/issues/1483)) ([d0c746a](https://github.com/andymai/brepkit/commit/d0c746ad65ac61f22574bd62281728c4a8883739))
* **operations:** mesh non-uniformly scaled spheres and tori ([#1694](https://github.com/andymai/brepkit/issues/1694)) ([9bac3b8](https://github.com/andymai/brepkit/commit/9bac3b8434aea787368b6abf0effdfbac135855c))
* **operations:** mirror NURBS faces by their flag alone ([#1699](https://github.com/andymai/brepkit/issues/1699)) ([cdc0e8b](https://github.com/andymai/brepkit/commit/cdc0e8bcc2c69344a75fa454ae84c0c99c08ef11))
* **operations:** normalize segmented revolve orientation ([#1237](https://github.com/andymai/brepkit/issues/1237)) ([cd7bc32](https://github.com/andymai/brepkit/commit/cd7bc3260d9babf2b9e48150fb6b8f8bfabfc444))
* **operations:** orient CDT face meshes by an area-weighted normal vote ([#1469](https://github.com/andymai/brepkit/issues/1469)) ([a2e029e](https://github.com/andymai/brepkit/commit/a2e029e31e764f1c7f10572c9b96399226622585))
* **operations:** per-face tessellation and classification of wavy-band faces ([#1265](https://github.com/andymai/brepkit/issues/1265)) ([458d0f7](https://github.com/andymai/brepkit/commit/458d0f72276743b78c7443bce5dbcd972be23fd6))
* **operations:** probe a tool's boundary before calling it contained ([#1673](https://github.com/andymai/brepkit/issues/1673)) ([1f30ac5](https://github.com/andymai/brepkit/commit/1f30ac5ba5cb1d7b4e07fdb57c6e65f9827aa69b))
* **operations:** reverse concave coaxial corner walls in curve-preserving lofts ([#1404](https://github.com/andymai/brepkit/issues/1404)) ([5a3e405](https://github.com/andymai/brepkit/commit/5a3e40533622e3c910b515e6f52da777cbdf68af))
* **operations:** reversed-traversal boundary samplers no longer drop polygon corners ([#1383](https://github.com/andymai/brepkit/issues/1383)) ([7866b9e](https://github.com/andymai/brepkit/commit/7866b9e7a02a29e5fca659b6ccef5e0dc09e77d6))
* **operations:** rewind mis-wound extrude profiles before building ([#1554](https://github.com/andymai/brepkit/issues/1554)) ([723dad7](https://github.com/andymai/brepkit/commit/723dad71fd39a5b09fd10e820f7705a3aa63ce05))
* **operations:** segmented revolve side wires must reverse with the face ([#1369](https://github.com/andymai/brepkit/issues/1369)) ([fe645a4](https://github.com/andymai/brepkit/commit/fe645a44bd278e9bc3934cb892b6ee66c7842cd0))
* **operations:** sign feature-recognition dihedrals and fix its hole, pocket and fillet rules ([#1701](https://github.com/andymai/brepkit/issues/1701)) ([3c9f3d5](https://github.com/andymai/brepkit/commit/3c9f3d50bc1aa0f2eec5ff318d9170eca3a5bdd9))
* **operations:** size NURBS interior grids by their own iso-line chords ([#1705](https://github.com/andymai/brepkit/issues/1705)) ([e2d09a4](https://github.com/andymai/brepkit/commit/e2d09a420eb69f2e4c2cc9e2dcddf5fd9a629109))
* **operations:** sum volume fluxes about a point near the solid ([#1707](https://github.com/andymai/brepkit/issues/1707)) ([932e810](https://github.com/andymai/brepkit/commit/932e810a28785bb85e2e83919924998f53cdb25e))
* **operations:** sweep and shared-cap wires reverse with their faces; strict orientation validation by default ([#1373](https://github.com/andymai/brepkit/issues/1373)) ([e5f1109](https://github.com/andymai/brepkit/commit/e5f1109edcf5879894d026160613fd693611c5d0))
* **operations:** sweep pipes and option sweeps as positioned ([#1438](https://github.com/andymai/brepkit/issues/1438)) ([621d4a8](https://github.com/andymai/brepkit/commit/621d4a8129c73787d0f47821e9f45b131ccfc759))
* **operations:** sweep profiles as positioned instead of re-centering on the path ([#1421](https://github.com/andymai/brepkit/issues/1421)) ([c9d9298](https://github.com/andymai/brepkit/commit/c9d9298ca4bc3f51c91adac4a464ec655f6302e0))
* **operations:** tessellate nested inner wires by even-odd nesting depth ([#1212](https://github.com/andymai/brepkit/issues/1212)) ([8126072](https://github.com/andymai/brepkit/commit/8126072ccd0ff5add6eeb409a0506ac6397fb375))
* **shell:** emit the chamfer strip a swallowed corner fillet collapses to ([#1324](https://github.com/andymai/brepkit/issues/1324)) ([b7f4cd3](https://github.com/andymai/brepkit/commit/b7f4cd3dfad683fe5f3756addc60da8fc108b80e))
* **wasm:** drop deprecated tsify into_wasm_abi impls ([#1625](https://github.com/andymai/brepkit/issues/1625)) ([ddb9804](https://github.com/andymai/brepkit/commit/ddb98049c6661ed805ce1e4f1d6ff3503f53d551))
* **xtask:** read the wasm-bindgen pin from the workspace manifest ([#1647](https://github.com/andymai/brepkit/issues/1647)) ([a3c51d6](https://github.com/andymai/brepkit/commit/a3c51d6939be15449e05fe1f50a0bb98f97c5683))


### Performance

* **algo:** clip sampled plane-analytic section chains to the face-pair overlap ([#1490](https://github.com/andymai/brepkit/issues/1490)) ([c295975](https://github.com/andymai/brepkit/commit/c2959752573233a95b20bf8efbc0ca57099acf51))
* **algo:** materialize deduped sections only when a duplicate exists ([#1454](https://github.com/andymai/brepkit/issues/1454)) ([b94429e](https://github.com/andymai/brepkit/commit/b94429e727c73f50e2d62e2c71ce3718ecb1cb3d))
* **algo:** reject coplanar-but-disjoint SD pairs with an oriented box ([#1200](https://github.com/andymai/brepkit/issues/1200)) ([6e28fce](https://github.com/andymai/brepkit/commit/6e28fce6832276bbb1e842e2eaaa888860897bd8))
* **blend:** O(E) sense lookup in orientation propagation ([#1468](https://github.com/andymai/brepkit/issues/1468)) ([8c21365](https://github.com/andymai/brepkit/commit/8c21365539dca93555d1c35321c1024f0d5633cb))
* **fillet:** stop tessellating every face to check for degeneracy ([#1248](https://github.com/andymai/brepkit/issues/1248)) ([73a4c2c](https://github.com/andymai/brepkit/commit/73a4c2cefa253bae9133c07b872412c9be9f33bf))
* **math:** solve plane-torus sections in closed form, not a 2D grid ([#1628](https://github.com/andymai/brepkit/issues/1628)) ([de626dd](https://github.com/andymai/brepkit/commit/de626dd1b3438cea3a28d0399dd7c8bed9f5ed5a))
* **math:** stop the grid seeder refining every close sample pair ([#1646](https://github.com/andymai/brepkit/issues/1646)) ([ce1af4f](https://github.com/andymai/brepkit/commit/ce1af4f63e80eb0300f62e912285c76cb89e4618))
* **operations:** batch compound_cut when the tools form one cluster ([#1198](https://github.com/andymai/brepkit/issues/1198)) ([a795086](https://github.com/andymai/brepkit/commit/a79508646899b472a4e79091de0f8b0e96a7c717))
* **operations:** cut contact-thin compound-cut tools in one arrangement ([#1590](https://github.com/andymai/brepkit/issues/1590)) ([6b6df4b](https://github.com/andymai/brepkit/commit/6b6df4b172a57011a454151cd0e2f617410a6445))
* **operations:** exact divergence-theorem volume for all-planar solids ([#1396](https://github.com/andymai/brepkit/issues/1396)) ([1933079](https://github.com/andymai/brepkit/commit/19330793a84219c662471f71a3466fb38e43d63a))
* **operations:** exact sag bound for display sphere tessellation ([#1389](https://github.com/andymai/brepkit/issues/1389)) ([7fa1f35](https://github.com/andymai/brepkit/commit/7fa1f356c1d4fdc8745ba7b1566825f7afca946b))
* **operations:** fuse_all uses the N-way fuse for connected clusters ([#1205](https://github.com/andymai/brepkit/issues/1205)) ([59c7dec](https://github.com/andymai/brepkit/commit/59c7decbe929ace9d44e17765b3aa96755f802a2))
* **operations:** resolve BK_TESS_TRACE once per process ([#1471](https://github.com/andymai/brepkit/issues/1471)) ([0d25f73](https://github.com/andymai/brepkit/commit/0d25f73bd1946219fee5459c28927f0e14248123))
* **operations:** short-circuit disjoint Cut to a target copy ([#1252](https://github.com/andymai/brepkit/issues/1252)) ([47ef2cb](https://github.com/andymai/brepkit/commit/47ef2cbf6afb04f8274d7d4b6b3b6f1d77061625))
* **operations:** spatial-hash the circle T-junction splice in solid tessellation ([#1502](https://github.com/andymai/brepkit/issues/1502)) ([b9f37f3](https://github.com/andymai/brepkit/commit/b9f37f3958a5ff375ddd78053e2aee74ca901e14))
* **operations:** tolerance-driven display tessellation for developable faces ([#1478](https://github.com/andymai/brepkit/issues/1478)) ([2ecfced](https://github.com/andymai/brepkit/commit/2ecfced115c9a4c9c52e0d42c94d23d2523da5ed))

## [3.6.1](https://github.com/andymai/brepkit/compare/v3.6.0...v3.6.1) (2026-09-24)


### Bug Fixes

* **blend:** close chamfered edges' ends and orient concave chamfers ([#1710](https://github.com/andymai/brepkit/issues/1710)) ([03b7377](https://github.com/andymai/brepkit/commit/03b737757df59d25d016057fd6e72ee85bb5bb8f))

## [3.6.0](https://github.com/andymai/brepkit/compare/v3.5.5...v3.6.0) (2026-09-24)


### Features

* **operations:** draft planar faces by turning their planes ([#1703](https://github.com/andymai/brepkit/issues/1703)) ([59afa95](https://github.com/andymai/brepkit/commit/59afa9538df77d2153437f78aac5afcdd2a3034c))


### Bug Fixes

* **operations:** sign feature-recognition dihedrals and fix its hole, pocket and fillet rules ([#1701](https://github.com/andymai/brepkit/issues/1701)) ([3c9f3d5](https://github.com/andymai/brepkit/commit/3c9f3d50bc1aa0f2eec5ff318d9170eca3a5bdd9))

## [3.5.5](https://github.com/andymai/brepkit/compare/v3.5.4...v3.5.5) (2026-09-24)


### Bug Fixes

* **operations:** close loft_smooth's shell on shared curved rails ([#1700](https://github.com/andymai/brepkit/issues/1700)) ([6c5acc0](https://github.com/andymai/brepkit/commit/6c5acc03fa3754561fe3a1e0c2a3f246530c9e96))

## [3.5.4](https://github.com/andymai/brepkit/compare/v3.5.3...v3.5.4) (2026-09-24)


### Bug Fixes

* **operations:** integrate planar faces exactly in solid_volume ([#1697](https://github.com/andymai/brepkit/issues/1697)) ([d38e20a](https://github.com/andymai/brepkit/commit/d38e20a7d470cfe462ce70b845a6b644a8e98c87))

## [3.5.3](https://github.com/andymai/brepkit/compare/v3.5.2...v3.5.3) (2026-09-24)


### Bug Fixes

* **operations:** mesh non-uniformly scaled spheres and tori ([#1694](https://github.com/andymai/brepkit/issues/1694)) ([9bac3b8](https://github.com/andymai/brepkit/commit/9bac3b8434aea787368b6abf0effdfbac135855c))

## [3.5.2](https://github.com/andymai/brepkit/compare/v3.5.1...v3.5.2) (2026-09-24)


### Bug Fixes

* **operations:** mirror NURBS faces by their flag alone ([#1699](https://github.com/andymai/brepkit/issues/1699)) ([cdc0e8b](https://github.com/andymai/brepkit/commit/cdc0e8bcc2c69344a75fa454ae84c0c99c08ef11))

## [3.5.1](https://github.com/andymai/brepkit/compare/v3.5.0...v3.5.1) (2026-09-24)


### Bug Fixes

* cut windows through cylinder and cone walls ([#1693](https://github.com/andymai/brepkit/issues/1693)) ([f41d00f](https://github.com/andymai/brepkit/commit/f41d00fdba44ee3346ce83cbc091592d5f9d2d04))

## [3.5.0](https://github.com/andymai/brepkit/compare/v3.4.19...v3.5.0) (2026-09-24)


### Features

* **operations:** make assemblies stable ([#1692](https://github.com/andymai/brepkit/issues/1692)) ([b48f771](https://github.com/andymai/brepkit/commit/b48f771e714823111ed2b879f40bb4f3662157fb))

## [3.4.19](https://github.com/andymai/brepkit/compare/v3.4.18...v3.4.19) (2026-09-24)


### Bug Fixes

* **operations:** keep analytic surface frames under transform ([#1691](https://github.com/andymai/brepkit/issues/1691)) ([bd547fa](https://github.com/andymai/brepkit/commit/bd547fa8fbf4760c54a624ce4cc48093e1089d67))

## [3.4.18](https://github.com/andymai/brepkit/compare/v3.4.17...v3.4.18) (2026-09-17)


### Bug Fixes

* **blend:** build the sharp-mitered corner for equal-radius adjacent fillets ([#1687](https://github.com/andymai/brepkit/issues/1687)) ([b2e3eae](https://github.com/andymai/brepkit/commit/b2e3eaeec1dcb09ec97c682976bda95caba6a172))

## [3.4.17](https://github.com/andymai/brepkit/compare/v3.4.16...v3.4.17) (2026-09-17)


### Bug Fixes

* **operations:** honour the requested chord deflection on trimmed fillet stripes ([#1685](https://github.com/andymai/brepkit/issues/1685)) ([2b6cff6](https://github.com/andymai/brepkit/commit/2b6cff683c84e580d60447f53648d1bbdeba30fe))

## [3.4.16](https://github.com/andymai/brepkit/compare/v3.4.15...v3.4.16) (2026-09-17)


### Bug Fixes

* **blend:** classify trihedral junctions before asserting the setback radius ([#1682](https://github.com/andymai/brepkit/issues/1682)) ([839a9e6](https://github.com/andymai/brepkit/commit/839a9e6af3eb355465047435e281fee3bddba7c7))
* **io:** preserve rational B-spline weights in STEP and read ELLIPSE placement axes ([#1683](https://github.com/andymai/brepkit/issues/1683)) ([be55b71](https://github.com/andymai/brepkit/commit/be55b711169e967b44d0d912349ce1c60aebfb21))

## [3.4.15](https://github.com/andymai/brepkit/compare/v3.4.14...v3.4.15) (2026-09-17)


### Bug Fixes

* **blend:** bound the trimmer's split guard by the coarse scan's step length ([#1680](https://github.com/andymai/brepkit/issues/1680)) ([6db7629](https://github.com/andymai/brepkit/commit/6db7629b525ec25bc1ce3145698c160b13fcca5d))

## [3.4.14](https://github.com/andymai/brepkit/compare/v3.4.13...v3.4.14) (2026-09-15)


### Bug Fixes

* **algo:** window boundary arc crossings on the native arc and trim riding sections ([#1677](https://github.com/andymai/brepkit/issues/1677)) ([943bbb7](https://github.com/andymai/brepkit/commit/943bbb707ecd32ec73f0188c05fb5af1891293e5))

## [3.4.13](https://github.com/andymai/brepkit/compare/v3.4.12...v3.4.13) (2026-09-15)


### Bug Fixes

* **algo:** sample boundary arcs natively in the same-domain detector ([#1675](https://github.com/andymai/brepkit/issues/1675)) ([15008bf](https://github.com/andymai/brepkit/commit/15008bf7e4fbb3f888f99cb9476097a7d0517ddf))

## [3.4.12](https://github.com/andymai/brepkit/compare/v3.4.11...v3.4.12) (2026-09-15)


### Bug Fixes

* **operations:** probe a tool's boundary before calling it contained ([#1673](https://github.com/andymai/brepkit/issues/1673)) ([1f30ac5](https://github.com/andymai/brepkit/commit/1f30ac5ba5cb1d7b4e07fdb57c6e65f9827aa69b))

## [3.4.11](https://github.com/andymai/brepkit/compare/v3.4.10...v3.4.11) (2026-09-15)


### Bug Fixes

* **algo:** clip coplanar sections against arcs, not their chords ([#1671](https://github.com/andymai/brepkit/issues/1671)) ([c7efdce](https://github.com/andymai/brepkit/commit/c7efdce04d9efb0662960f077f7e214ed2c205ed))

## [3.4.10](https://github.com/andymai/brepkit/compare/v3.4.9...v3.4.10) (2026-09-15)


### Bug Fixes

* **algo:** unwrap a periodic band's rim pieces past the surface seam by continuity ([#1669](https://github.com/andymai/brepkit/issues/1669)) ([23ba86b](https://github.com/andymai/brepkit/commit/23ba86b9204c17485873a4d159daac3dedaa48d7))

## [3.4.9](https://github.com/andymai/brepkit/compare/v3.4.8...v3.4.9) (2026-09-15)


### Bug Fixes

* **algo:** cut a pin bore through a knuckle fused to an on-axis bracket exactly ([#1667](https://github.com/andymai/brepkit/issues/1667)) ([9d165fb](https://github.com/andymai/brepkit/commit/9d165fb14d12da1fcd2f065f1fe0d7d900dc9fe3))
* **algo:** fuse a barrel whose axis lies on a bracket's edge exactly ([#1666](https://github.com/andymai/brepkit/issues/1666)) ([ebf46ea](https://github.com/andymai/brepkit/commit/ebf46ea2e0ee93ef76e432821908eec6a1026380))

## [3.4.8](https://github.com/andymai/brepkit/compare/v3.4.7...v3.4.8) (2026-09-15)


### Bug Fixes

* **algo:** re-sample a sub-face classified on the opposing boundary; mesh pinched loops ([#1663](https://github.com/andymai/brepkit/issues/1663)) ([6e2bcfc](https://github.com/andymai/brepkit/commit/6e2bcfc182a48b54495dc1d3803f515510656bed))

## [3.4.7](https://github.com/andymai/brepkit/compare/v3.4.6...v3.4.7) (2026-09-15)


### Bug Fixes

* **algo:** a section loop enclosed by another loop is a hole of the enclosing disc ([#1661](https://github.com/andymai/brepkit/issues/1661)) ([e8db9ac](https://github.com/andymai/brepkit/commit/e8db9ac427c77247e33a6a4adf0fe4280d5b6d8b))

## [3.4.6](https://github.com/andymai/brepkit/compare/v3.4.5...v3.4.6) (2026-09-15)


### Bug Fixes

* **algo:** a section loop that encloses a face's hole takes that hole into its disc ([#1659](https://github.com/andymai/brepkit/issues/1659)) ([b4ee691](https://github.com/andymai/brepkit/commit/b4ee6913a693670cf519d311b1e06742b54af543))

## [3.4.5](https://github.com/andymai/brepkit/compare/v3.4.4...v3.4.5) (2026-09-15)


### Bug Fixes

* **algo:** coaxial same-domain pairs take their orientation from the surface normal ([#1657](https://github.com/andymai/brepkit/issues/1657)) ([5dedd02](https://github.com/andymai/brepkit/commit/5dedd02feb4350bbb5f07f078d0bea6e820bfc91))

## [3.4.4](https://github.com/andymai/brepkit/compare/v3.4.3...v3.4.4) (2026-09-15)


### Bug Fixes

* **blend:** notch untouched caps and seed the orientation repair at prism corners ([#1654](https://github.com/andymai/brepkit/issues/1654)) ([b156f47](https://github.com/andymai/brepkit/commit/b156f47e6e5b989f401038c95c1b947d8ff61f6e))

## [3.4.3](https://github.com/andymai/brepkit/compare/v3.4.2...v3.4.3) (2026-09-15)


### Bug Fixes

* **blend:** stop sharp-cornered fillets emitting twin edges ([#1650](https://github.com/andymai/brepkit/issues/1650)) ([f90645f](https://github.com/andymai/brepkit/commit/f90645f913a222d8acc6b42c49e3a8b745697508))

## [3.4.2](https://github.com/andymai/brepkit/compare/v3.4.1...v3.4.2) (2026-09-14)


### Bug Fixes

* **xtask:** read the wasm-bindgen pin from the workspace manifest ([#1647](https://github.com/andymai/brepkit/issues/1647)) ([a3c51d6](https://github.com/andymai/brepkit/commit/a3c51d6939be15449e05fe1f50a0bb98f97c5683))


### Performance

* **math:** stop the grid seeder refining every close sample pair ([#1646](https://github.com/andymai/brepkit/issues/1646)) ([ce1af4f](https://github.com/andymai/brepkit/commit/ce1af4f63e80eb0300f62e912285c76cb89e4618))

## [3.4.1](https://github.com/andymai/brepkit/compare/v3.4.0...v3.4.1) (2026-09-14)


### Bug Fixes

* **measure:** bound trimmed cylinder and cone faces by their edges ([#1641](https://github.com/andymai/brepkit/issues/1641)) ([c011ff4](https://github.com/andymai/brepkit/commit/c011ff4b8046d285b116172281b35d59735f8bf7))

## [3.4.0](https://github.com/andymai/brepkit/compare/v3.3.9...v3.4.0) (2026-09-03)


### Features

* **blend:** complete corrected fillet cutover ([#1631](https://github.com/andymai/brepkit/issues/1631)) ([a7ba558](https://github.com/andymai/brepkit/commit/a7ba558dc6681acf8f70e4a586e8887a7a0db544))

## [3.3.9](https://github.com/andymai/brepkit/compare/v3.3.8...v3.3.9) (2026-08-28)


### Performance

* **math:** solve plane-torus sections in closed form, not a 2D grid ([#1628](https://github.com/andymai/brepkit/issues/1628)) ([de626dd](https://github.com/andymai/brepkit/commit/de626dd1b3438cea3a28d0399dd7c8bed9f5ed5a))

## [3.3.8](https://github.com/andymai/brepkit/compare/v3.3.7...v3.3.8) (2026-08-24)


### Bug Fixes

* **wasm:** drop deprecated tsify into_wasm_abi impls ([#1625](https://github.com/andymai/brepkit/issues/1625)) ([ddb9804](https://github.com/andymai/brepkit/commit/ddb98049c6661ed805ce1e4f1d6ff3503f53d551))

## [3.3.7](https://github.com/andymai/brepkit/compare/v3.3.6...v3.3.7) (2026-08-15)


### Bug Fixes

* **algo:** fall back to the chord when a pcurve is stale at a welded junction ([#1616](https://github.com/andymai/brepkit/issues/1616)) ([34dc759](https://github.com/andymai/brepkit/commit/34dc75931f8c34aa189248df094cb89bb1e2e363))

## [3.3.6](https://github.com/andymai/brepkit/compare/v3.3.5...v3.3.6) (2026-08-14)


### Bug Fixes

* **algo:** weld wire vertices across faces at the marched-drift band ([#1612](https://github.com/andymai/brepkit/issues/1612)) ([feb8ef2](https://github.com/andymai/brepkit/commit/feb8ef272f52a524c20f9ef987d2a2832ad7979b))

## [3.3.5](https://github.com/andymai/brepkit/compare/v3.3.4...v3.3.5) (2026-08-14)


### Bug Fixes

* **algo:** co-register interior junction UVs after T-splits ([#1609](https://github.com/andymai/brepkit/issues/1609)) ([c78629e](https://github.com/andymai/brepkit/commit/c78629e4beb00a9c9499f69b1114342689efdb0d))

## [3.3.4](https://github.com/andymai/brepkit/compare/v3.3.3...v3.3.4) (2026-08-14)


### Bug Fixes

* **algo:** junction-gated bands for T-splits on marched sections ([#1606](https://github.com/andymai/brepkit/issues/1606)) ([fd4fa9e](https://github.com/andymai/brepkit/commit/fd4fa9e9877bd4936228d2753ecef3c656d66e50))

## [3.3.3](https://github.com/andymai/brepkit/compare/v3.3.2...v3.3.3) (2026-08-14)


### Bug Fixes

* **algo:** co-register section UVs with the boundary graph on curved faces ([#1603](https://github.com/andymai/brepkit/issues/1603)) ([de911f8](https://github.com/andymai/brepkit/commit/de911f8bd753296ab2846e421ca77fb0f3b900dd))

## [3.3.2](https://github.com/andymai/brepkit/compare/v3.3.1...v3.3.2) (2026-08-14)


### Bug Fixes

* **math:** chain plane-NURBS grid crossings by cell connectivity ([#1601](https://github.com/andymai/brepkit/issues/1601)) ([61d2a4e](https://github.com/andymai/brepkit/commit/61d2a4e843c7f46567c34f62486d5108066ee058))

## [3.3.1](https://github.com/andymai/brepkit/compare/v3.3.0...v3.3.1) (2026-08-14)


### Bug Fixes

* **algo:** close marched-section junction gaps and split non-periodic no-seam quads ([#1599](https://github.com/andymai/brepkit/issues/1599)) ([5687f33](https://github.com/andymai/brepkit/commit/5687f3303b2606b6e1b6f6354194a66acdc78e33))

## [3.3.0](https://github.com/andymai/brepkit/compare/v3.2.39...v3.3.0) (2026-08-14)


### Features

* **algo:** march quadric x NURBS face pairs into real sections ([#1596](https://github.com/andymai/brepkit/issues/1596)) ([80135e6](https://github.com/andymai/brepkit/commit/80135e6eb4a7accf3acf97063e1935f702140cc5))

## [3.2.39](https://github.com/andymai/brepkit/compare/v3.2.38...v3.2.39) (2026-08-14)


### Bug Fixes

* **operations:** emit the exact bilinear patch for twisted sweep quads ([#1594](https://github.com/andymai/brepkit/issues/1594)) ([64f54f8](https://github.com/andymai/brepkit/commit/64f54f8fa049ab81960910cdc82dcc63f217d7fb))

## [3.2.38](https://github.com/andymai/brepkit/compare/v3.2.37...v3.2.38) (2026-08-13)


### Performance

* **operations:** cut contact-thin compound-cut tools in one arrangement ([#1590](https://github.com/andymai/brepkit/issues/1590)) ([6b6df4b](https://github.com/andymai/brepkit/commit/6b6df4b172a57011a454151cd0e2f617410a6445))

## [3.2.37](https://github.com/andymai/brepkit/compare/v3.2.36...v3.2.37) (2026-08-13)


### Bug Fixes

* **algo:** split hole-riding section windows at collinear-overlap ends ([#1587](https://github.com/andymai/brepkit/issues/1587)) ([f40d062](https://github.com/andymai/brepkit/commit/f40d062270b4557c9430a253ae13292faa3ad908))

## [3.2.36](https://github.com/andymai/brepkit/compare/v3.2.35...v3.2.36) (2026-08-13)


### Bug Fixes

* **algo:** close the 4x4 base fuse — pocket-mouth islands and group demotion ([#1581](https://github.com/andymai/brepkit/issues/1581)) ([8d096cc](https://github.com/andymai/brepkit/commit/8d096cc0f96529c8c9a1b15d7b877c447b4374b5))

## [3.2.35](https://github.com/andymai/brepkit/compare/v3.2.34...v3.2.35) (2026-08-13)


### Bug Fixes

* **algo:** close the spacer foot fuse — hole probes, in-hole sections, orientation vote ([#1578](https://github.com/andymai/brepkit/issues/1578)) ([9d47b18](https://github.com/andymai/brepkit/commit/9d47b189ef1a23d776c48678e23adc84d068ca6b))

## [3.2.34](https://github.com/andymai/brepkit/compare/v3.2.33...v3.2.34) (2026-08-13)


### Bug Fixes

* **math:** exact radical-plane section for offset parallel equal-angle cones ([#1573](https://github.com/andymai/brepkit/issues/1573)) ([8ebd333](https://github.com/andymai/brepkit/commit/8ebd333302a3a805eb1205534a7243dbbac43712))

## [3.2.33](https://github.com/andymai/brepkit/compare/v3.2.32...v3.2.33) (2026-08-13)


### Bug Fixes

* **algo:** skip open-curve windowing on fragmented curve populations ([#1571](https://github.com/andymai/brepkit/issues/1571)) ([0e1cbc1](https://github.com/andymai/brepkit/commit/0e1cbc19f51bc958cfb5243e9526a4324f734124))

## [3.2.32](https://github.com/andymai/brepkit/compare/v3.2.31...v3.2.32) (2026-08-12)


### Bug Fixes

* **algo:** test circular holes analytically in the ray-cast classifier ([#1567](https://github.com/andymai/brepkit/issues/1567)) ([d2b84cf](https://github.com/andymai/brepkit/commit/d2b84cf6133eb5c46ea74a202dca9369923c144d))

## [3.2.31](https://github.com/andymai/brepkit/compare/v3.2.30...v3.2.31) (2026-08-12)


### Bug Fixes

* **algo:** close hole-dangling fence loops and weave them into the hole ([#1563](https://github.com/andymai/brepkit/issues/1563)) ([71951c6](https://github.com/andymai/brepkit/commit/71951c6f51b6c6354af09d078dc4b0e0a0cbcfd4))

## [3.2.30](https://github.com/andymai/brepkit/compare/v3.2.29...v3.2.30) (2026-08-12)


### Bug Fixes

* **algo:** window open marched sections between non-plane faces ([#1559](https://github.com/andymai/brepkit/issues/1559)) ([c514e33](https://github.com/andymai/brepkit/commit/c514e332f87367f61a0fbc22d316aa8522186efa))

## [3.2.29](https://github.com/andymai/brepkit/compare/v3.2.28...v3.2.29) (2026-08-12)


### Bug Fixes

* **operations:** rewind mis-wound extrude profiles before building ([#1554](https://github.com/andymai/brepkit/issues/1554)) ([723dad7](https://github.com/andymai/brepkit/commit/723dad71fd39a5b09fd10e820f7705a3aa63ce05))

## [3.2.28](https://github.com/andymai/brepkit/compare/v3.2.27...v3.2.28) (2026-08-12)


### Bug Fixes

* **algo:** nest contained free loops as holes in the synthesized cap ([#1552](https://github.com/andymai/brepkit/issues/1552)) ([ad1afac](https://github.com/andymai/brepkit/commit/ad1afac3c86faa078559a63773dddb46232ee16c))

## [3.2.27](https://github.com/andymai/brepkit/compare/v3.2.26...v3.2.27) (2026-08-12)


### Bug Fixes

* **algo:** compare closed-curve directions by tangent, not parameter frame ([#1550](https://github.com/andymai/brepkit/issues/1550)) ([911e887](https://github.com/andymai/brepkit/commit/911e8877e55785d758a65d74604aca8790cbd6ac))

## [3.2.26](https://github.com/andymai/brepkit/compare/v3.2.25...v3.2.26) (2026-08-12)


### Bug Fixes

* **algo:** decide closed-edge winding by curve direction, not convention ([#1548](https://github.com/andymai/brepkit/issues/1548)) ([c1702d0](https://github.com/andymai/brepkit/commit/c1702d0f9fcac695aaee677eb2b006857a9def47))

## [3.2.25](https://github.com/andymai/brepkit/compare/v3.2.24...v3.2.25) (2026-08-12)


### Bug Fixes

* **algo:** orient split-edge images by endpoint chaining ([#1546](https://github.com/andymai/brepkit/issues/1546)) ([22230d0](https://github.com/andymai/brepkit/commit/22230d0c21a3e6a604e29d9cfd1e50762e947b61))

## [3.2.24](https://github.com/andymai/brepkit/compare/v3.2.23...v3.2.24) (2026-08-12)


### Bug Fixes

* **algo:** gate split-hole attachment on area dominance ([#1544](https://github.com/andymai/brepkit/issues/1544)) ([6ab89b6](https://github.com/andymai/brepkit/commit/6ab89b669d01e354e3647c1d203a84eb48485ecd))

## [3.2.23](https://github.com/andymai/brepkit/compare/v3.2.22...v3.2.23) (2026-08-12)


### Bug Fixes

* **algo:** span a rim arc the way the kernel defines it, not the short way ([#1540](https://github.com/andymai/brepkit/issues/1540)) ([ed8dfc7](https://github.com/andymai/brepkit/commit/ed8dfc798866b462ecba9587d4cc078674cbaa39))
* **measure:** count cavity shells in volume, area and centre of mass ([#1541](https://github.com/andymai/brepkit/issues/1541)) ([5ffdb4a](https://github.com/andymai/brepkit/commit/5ffdb4a1a30de2903f6b4c2ea4ff2c4bfc08c022))

## [3.2.22](https://github.com/andymai/brepkit/compare/v3.2.21...v3.2.22) (2026-08-10)


### Bug Fixes

* **algo:** cross a band's rim arcs when trimming a faceted-ramp section ([#1534](https://github.com/andymai/brepkit/issues/1534)) ([4970aa9](https://github.com/andymai/brepkit/commit/4970aa9fbfcc76b8f2990443d483c2cb6a6dde70))

## [3.2.21](https://github.com/andymai/brepkit/compare/v3.2.20...v3.2.21) (2026-08-10)


### Bug Fixes

* **algo:** cut a cylinder band at the ring sections, not only at the notch ([#1530](https://github.com/andymai/brepkit/issues/1530)) ([76eb71f](https://github.com/andymai/brepkit/commit/76eb71f75bd77592b876463b596ab052e5e3bac3))

## [3.2.20](https://github.com/andymai/brepkit/compare/v3.2.19...v3.2.20) (2026-08-10)


### Bug Fixes

* **check:** count a ray hit in a face hole as no crossing ([#1526](https://github.com/andymai/brepkit/issues/1526)) ([fce8068](https://github.com/andymai/brepkit/commit/fce80681d6c525ef817e24e85bce5fe0925c3611))

## [3.2.19](https://github.com/andymai/brepkit/compare/v3.2.18...v3.2.19) (2026-08-10)


### Bug Fixes

* **math:** bound CDT constraint recovery so a runaway cannot abort the kernel ([#1520](https://github.com/andymai/brepkit/issues/1520)) ([87407b9](https://github.com/andymai/brepkit/commit/87407b90f4da5643efde37dba588ba7a3edabb73))

## [3.2.18](https://github.com/andymai/brepkit/compare/v3.2.17...v3.2.18) (2026-08-09)


### Bug Fixes

* **algo:** clip a holed face's section to the true arc, not its chord ([#1510](https://github.com/andymai/brepkit/issues/1510)) ([#1514](https://github.com/andymai/brepkit/issues/1514)) ([12f85f6](https://github.com/andymai/brepkit/commit/12f85f6ca8a328ef097c2e3b667cd32341f36c35))

## [3.2.17](https://github.com/andymai/brepkit/compare/v3.2.16...v3.2.17) (2026-08-09)


### Bug Fixes

* **io:** pin the [#1510](https://github.com/andymai/brepkit/issues/1510) label-bracket fuse repro and the probes that found it ([#1512](https://github.com/andymai/brepkit/issues/1512)) ([c59f0db](https://github.com/andymai/brepkit/commit/c59f0db16d8a5ea053639c26cc187676b5284d54))

## [3.2.16](https://github.com/andymai/brepkit/compare/v3.2.15...v3.2.16) (2026-08-09)


### Bug Fixes

* **operations:** make the tessellation phase timer a wasm no-op ([#1506](https://github.com/andymai/brepkit/issues/1506)) ([b04e0bf](https://github.com/andymai/brepkit/commit/b04e0bfda9725b52fe81064fffe5263e83343d9c))

## [3.2.15](https://github.com/andymai/brepkit/compare/v3.2.14...v3.2.15) (2026-08-09)


### Performance

* **operations:** spatial-hash the circle T-junction splice in solid tessellation ([#1502](https://github.com/andymai/brepkit/issues/1502)) ([b9f37f3](https://github.com/andymai/brepkit/commit/b9f37f3958a5ff375ddd78053e2aee74ca901e14))

## [3.2.14](https://github.com/andymai/brepkit/compare/v3.2.13...v3.2.14) (2026-08-09)


### Bug Fixes

* **operations:** false trivial-containment on thin revolved cutters + untrimmed-arc volume misreads ([#1501](https://github.com/andymai/brepkit/issues/1501)) ([ca8c1ad](https://github.com/andymai/brepkit/commit/ca8c1ad35e406e4510c20a889b63977afb2c360f))

## [3.2.13](https://github.com/andymai/brepkit/compare/v3.2.12...v3.2.13) (2026-08-09)


### Bug Fixes

* **operations:** bail compound_cut batching on fallback-tainted cluster fuses ([#1495](https://github.com/andymai/brepkit/issues/1495)) ([e78d905](https://github.com/andymai/brepkit/commit/e78d905cd85cd07b640d90fab8d65aef06a24c73))

## [3.2.12](https://github.com/andymai/brepkit/compare/v3.2.11...v3.2.12) (2026-08-09)


### Performance

* **algo:** clip sampled plane-analytic section chains to the face-pair overlap ([#1490](https://github.com/andymai/brepkit/issues/1490)) ([c295975](https://github.com/andymai/brepkit/commit/c2959752573233a95b20bf8efbc0ca57099acf51))

## [3.2.11](https://github.com/andymai/brepkit/compare/v3.2.10...v3.2.11) (2026-08-09)


### Bug Fixes

* **operations:** cover constraint-recovery Steiner vertices in the CDT lift ([#1489](https://github.com/andymai/brepkit/issues/1489)) ([5358552](https://github.com/andymai/brepkit/commit/5358552b7067cd021603972e8e3c9e94b1121149))

## [3.2.10](https://github.com/andymai/brepkit/compare/v3.2.9...v3.2.10) (2026-08-09)


### Bug Fixes

* **operations:** map pipe sampling into the path's domain ([#1483](https://github.com/andymai/brepkit/issues/1483)) ([d0c746a](https://github.com/andymai/brepkit/commit/d0c746ad65ac61f22574bd62281728c4a8883739))

## [3.2.9](https://github.com/andymai/brepkit/compare/v3.2.8...v3.2.9) (2026-08-09)


### Performance

* **operations:** tolerance-driven display tessellation for developable faces ([#1478](https://github.com/andymai/brepkit/issues/1478)) ([2ecfced](https://github.com/andymai/brepkit/commit/2ecfced115c9a4c9c52e0d42c94d23d2523da5ed))

## [3.2.8](https://github.com/andymai/brepkit/compare/v3.2.7...v3.2.8) (2026-08-09)


### Bug Fixes

* **operations:** give degenerate-locus points their predecessor's u in the CDT unwrap ([#1475](https://github.com/andymai/brepkit/issues/1475)) ([52fbb88](https://github.com/andymai/brepkit/commit/52fbb886f0c23967f742da34205074c00ef1c3e9))

## [3.2.7](https://github.com/andymai/brepkit/compare/v3.2.6...v3.2.7) (2026-08-09)


### Performance

* **operations:** resolve BK_TESS_TRACE once per process ([#1471](https://github.com/andymai/brepkit/issues/1471)) ([0d25f73](https://github.com/andymai/brepkit/commit/0d25f73bd1946219fee5459c28927f0e14248123))

## [3.2.6](https://github.com/andymai/brepkit/compare/v3.2.5...v3.2.6) (2026-08-09)


### Bug Fixes

* **operations:** orient CDT face meshes by an area-weighted normal vote ([#1469](https://github.com/andymai/brepkit/issues/1469)) ([a2e029e](https://github.com/andymai/brepkit/commit/a2e029e31e764f1c7f10572c9b96399226622585))


### Performance

* **blend:** O(E) sense lookup in orientation propagation ([#1468](https://github.com/andymai/brepkit/issues/1468)) ([8c21365](https://github.com/andymai/brepkit/commit/8c21365539dca93555d1c35321c1024f0d5633cb))

## [3.2.5](https://github.com/andymai/brepkit/compare/v3.2.4...v3.2.5) (2026-08-08)


### Bug Fixes

* **blend:** close the fillet junction lens and pinch classes (grouped-scoop cases 2+3) ([#1465](https://github.com/andymai/brepkit/issues/1465)) ([b74c9ac](https://github.com/andymai/brepkit/commit/b74c9ac8b168bdc5eedf03d428755e19aa05eda8))
* **blend:** emit orientation-consistent faces from the v2 fillet ([#1466](https://github.com/andymai/brepkit/issues/1466)) ([f1b2cd1](https://github.com/andymai/brepkit/commit/f1b2cd143e60b434ac7746441fbfbf0c1abe7de2))

## [3.2.4](https://github.com/andymai/brepkit/compare/v3.2.3...v3.2.4) (2026-08-08)


### Bug Fixes

* **algo:** keep pinch-shim faces through within-rank same-domain dedup ([#1463](https://github.com/andymai/brepkit/issues/1463)) ([2d50f28](https://github.com/andymai/brepkit/commit/2d50f281cb6e12a2eb22cb8eef4bc5bf79e017d7))

## [3.2.3](https://github.com/andymai/brepkit/compare/v3.2.2...v3.2.3) (2026-08-08)


### Bug Fixes

* **blend:** close the closed-rim and mixed-radius fillet classes (scoop repro 56 → 0 free) ([#1460](https://github.com/andymai/brepkit/issues/1460)) ([a128062](https://github.com/andymai/brepkit/commit/a1280628498e1f9147b93004cbc438771e3bf7cc))

## [3.2.2](https://github.com/andymai/brepkit/compare/v3.2.1...v3.2.2) (2026-08-08)


### Bug Fixes

* **blend:** trimmer and corner hardening from the closed-rim scoop repro ([#1457](https://github.com/andymai/brepkit/issues/1457)) ([65096a2](https://github.com/andymai/brepkit/commit/65096a212634b11c24fa8133b0cd6d353247cf87))

## [3.2.1](https://github.com/andymai/brepkit/compare/v3.2.0...v3.2.1) (2026-08-08)


### Bug Fixes

* **algo:** DCEL rescue for non-periodic band grand tours ([#1453](https://github.com/andymai/brepkit/issues/1453)) ([53536cc](https://github.com/andymai/brepkit/commit/53536cc61751b378e454fde67d131ef86e550b89))


### Performance

* **algo:** materialize deduped sections only when a duplicate exists ([#1454](https://github.com/andymai/brepkit/issues/1454)) ([b94429e](https://github.com/andymai/brepkit/commit/b94429e727c73f50e2d62e2c71ce3718ecb1cb3d))

## [3.2.0](https://github.com/andymai/brepkit/compare/v3.1.4...v3.2.0) (2026-08-08)


### Features

* **operations:** mesh-fallback counter and simplify-honoring boolean bindings ([#1450](https://github.com/andymai/brepkit/issues/1450)) ([62b4719](https://github.com/andymai/brepkit/commit/62b471918280eff4206e1f886e11cef4e0d8fef3))

## [3.1.4](https://github.com/andymai/brepkit/compare/v3.1.3...v3.1.4) (2026-08-08)


### Bug Fixes

* **operations:** exact miter sweep via domain-correct frames and a shared bisector ring ([#1448](https://github.com/andymai/brepkit/issues/1448)) ([6cc0ab0](https://github.com/andymai/brepkit/commit/6cc0ab09e147c16ca55f1240e9b70df37fbc8261))

## [3.1.3](https://github.com/andymai/brepkit/compare/v3.1.2...v3.1.3) (2026-08-08)


### Bug Fixes

* **operations:** sweep pipes and option sweeps as positioned ([#1438](https://github.com/andymai/brepkit/issues/1438)) ([621d4a8](https://github.com/andymai/brepkit/commit/621d4a8129c73787d0f47821e9f45b131ccfc759))

## [3.1.2](https://github.com/andymai/brepkit/compare/v3.1.1...v3.1.2) (2026-08-08)


### Bug Fixes

* **operations:** assemble the shell rim from sorted boundary edges ([#1434](https://github.com/andymai/brepkit/issues/1434)) ([1799017](https://github.com/andymai/brepkit/commit/17990172da7e41f3beb47bb560f62145a79401e5))
* **operations:** correct the shell cavity face senses end to end ([#1435](https://github.com/andymai/brepkit/issues/1435)) ([ea8204f](https://github.com/andymai/brepkit/commit/ea8204fab9144bf046fb23190fbc3ec024c54394))

## [3.1.1](https://github.com/andymai/brepkit/compare/v3.1.0...v3.1.1) (2026-08-08)


### Bug Fixes

* **algo:** peel pendant sections in deterministic order ([#1432](https://github.com/andymai/brepkit/issues/1432)) ([364d556](https://github.com/andymai/brepkit/commit/364d5569f5d818f52c358706e9d9279857b46067))

## [3.1.0](https://github.com/andymai/brepkit/compare/v3.0.2...v3.1.0) (2026-08-08)


### Features

* **operations:** analytic sweep along closed planar line/arc spines ([#1427](https://github.com/andymai/brepkit/issues/1427)) ([1d8c4ad](https://github.com/andymai/brepkit/commit/1d8c4adb0d7d5042c827d6d77de16a237c1fda66))

## [3.0.2](https://github.com/andymai/brepkit/compare/v3.0.1...v3.0.2) (2026-08-08)


### Bug Fixes

* **operations:** drop sub-resolution polygons in mixed boolean assembly ([#1423](https://github.com/andymai/brepkit/issues/1423)) ([56da284](https://github.com/andymai/brepkit/commit/56da2846891ccf3bcb45eb9ad8201a37e91c8579))

## [3.0.1](https://github.com/andymai/brepkit/compare/v3.0.0...v3.0.1) (2026-08-08)


### Bug Fixes

* **operations:** sweep profiles as positioned instead of re-centering on the path ([#1421](https://github.com/andymai/brepkit/issues/1421)) ([c9d9298](https://github.com/andymai/brepkit/commit/c9d9298ca4bc3f51c91adac4a464ec655f6302e0))

## [3.0.0](https://github.com/andymai/brepkit/compare/v2.129.15...v3.0.0) (2026-08-07)


### ⚠ BREAKING CHANGES

* brepkit 3.0.0 and later are licensed AGPL-3.0-only with a commercial option; versions through 2.129.x remain MIT OR Apache-2.0.

### Features

* relicense under AGPL-3.0-only with commercial licensing option ([#1416](https://github.com/andymai/brepkit/issues/1416)) ([bd7d1ba](https://github.com/andymai/brepkit/commit/bd7d1ba7de6b88a5e997e5281e00a96be30f597f))

## [2.129.15](https://github.com/andymai/brepkit/compare/v2.129.14...v2.129.15) (2026-08-07)


### Bug Fixes

* **operations:** centralize the sphere-patch plane thresholds on kernel tolerance ([#1410](https://github.com/andymai/brepkit/issues/1410)) ([43e597f](https://github.com/andymai/brepkit/commit/43e597f74d98c894bb1bd23f1cf2ed972484c5dd))

## [2.129.14](https://github.com/andymai/brepkit/compare/v2.129.13...v2.129.14) (2026-08-07)


### Bug Fixes

* **operations:** correct the box-sphere octant shortcut and sphere-patch classification ([#1408](https://github.com/andymai/brepkit/issues/1408)) ([3159636](https://github.com/andymai/brepkit/commit/31596366768a20043498fd985459a5dd82617c1d))

## [2.129.13](https://github.com/andymai/brepkit/compare/v2.129.12...v2.129.13) (2026-08-07)


### Bug Fixes

* **operations:** reverse concave coaxial corner walls in curve-preserving lofts ([#1404](https://github.com/andymai/brepkit/issues/1404)) ([5a3e405](https://github.com/andymai/brepkit/commit/5a3e40533622e3c910b515e6f52da777cbdf68af))

## [2.129.12](https://github.com/andymai/brepkit/compare/v2.129.11...v2.129.12) (2026-08-07)


### Bug Fixes

* **io:** re-ground the mixed-socket attribution on the directed half-edge oracle ([#1402](https://github.com/andymai/brepkit/issues/1402)) ([e7e1ff1](https://github.com/andymai/brepkit/commit/e7e1ff115dfbd6d96587c79f69b06c175beb07c0))

## [2.129.11](https://github.com/andymai/brepkit/compare/v2.129.10...v2.129.11) (2026-08-07)


### Performance

* **operations:** exact divergence-theorem volume for all-planar solids ([#1396](https://github.com/andymai/brepkit/issues/1396)) ([1933079](https://github.com/andymai/brepkit/commit/19330793a84219c662471f71a3466fb38e43d63a))

## [2.129.10](https://github.com/andymai/brepkit/compare/v2.129.9...v2.129.10) (2026-08-07)


### Bug Fixes

* **algo:** classify plane split loops on arc-true via-frame polygons ([#1394](https://github.com/andymai/brepkit/issues/1394)) ([f530e58](https://github.com/andymai/brepkit/commit/f530e58f187f7c9720c37910b52c44a95ca2e4bc))

## [2.129.9](https://github.com/andymai/brepkit/compare/v2.129.8...v2.129.9) (2026-08-06)


### Bug Fixes

* **math:** guard CDT constrained-crossing split against welded intersection vertices ([#1391](https://github.com/andymai/brepkit/issues/1391)) ([4c72b07](https://github.com/andymai/brepkit/commit/4c72b0742d10f0b78950598678df2c52cbc51359))


### Performance

* **operations:** exact sag bound for display sphere tessellation ([#1389](https://github.com/andymai/brepkit/issues/1389)) ([7fa1f35](https://github.com/andymai/brepkit/commit/7fa1f356c1d4fdc8745ba7b1566825f7afca946b))

## [2.129.8](https://github.com/andymai/brepkit/compare/v2.129.7...v2.129.8) (2026-08-06)


### Bug Fixes

* **check:** planar fan triangulation uses signed areas ([#1385](https://github.com/andymai/brepkit/issues/1385)) ([76e5054](https://github.com/andymai/brepkit/commit/76e505450d70c549d23a78e008377ef63dde6a47))

## [2.129.7](https://github.com/andymai/brepkit/compare/v2.129.6...v2.129.7) (2026-08-06)


### Bug Fixes

* **operations:** reversed-traversal boundary samplers no longer drop polygon corners ([#1383](https://github.com/andymai/brepkit/issues/1383)) ([7866b9e](https://github.com/andymai/brepkit/commit/7866b9e7a02a29e5fca659b6ccef5e0dc09e77d6))

## [2.129.6](https://github.com/andymai/brepkit/compare/v2.129.5...v2.129.6) (2026-08-06)


### Bug Fixes

* **math:** extend plane-cone section chains to the v_max boundary ([#1379](https://github.com/andymai/brepkit/issues/1379)) ([c6dbc14](https://github.com/andymai/brepkit/commit/c6dbc14af736f9493acd81edd21798fad5cbaf47))

## [2.129.5](https://github.com/andymai/brepkit/compare/v2.129.4...v2.129.5) (2026-08-06)


### Bug Fixes

* **operations:** close the orientation-emission campaign; check_orientation defaults on ([#1377](https://github.com/andymai/brepkit/issues/1377)) ([15fadd5](https://github.com/andymai/brepkit/commit/15fadd58d8812b4051e3282cc3678e6451960494))

## [2.129.4](https://github.com/andymai/brepkit/compare/v2.129.3...v2.129.4) (2026-08-05)


### Bug Fixes

* **operations:** sweep and shared-cap wires reverse with their faces; strict orientation validation by default ([#1373](https://github.com/andymai/brepkit/issues/1373)) ([e5f1109](https://github.com/andymai/brepkit/commit/e5f1109edcf5879894d026160613fd693611c5d0))

## [2.129.3](https://github.com/andymai/brepkit/compare/v2.129.2...v2.129.3) (2026-08-05)


### Bug Fixes

* **operations:** extrude side wires must match cap traversal senses ([#1371](https://github.com/andymai/brepkit/issues/1371)) ([fa78e5f](https://github.com/andymai/brepkit/commit/fa78e5f4cc64acd2b71d7b8f6b56d4d4cff37984))

## [2.129.2](https://github.com/andymai/brepkit/compare/v2.129.1...v2.129.2) (2026-08-05)


### Bug Fixes

* **operations:** segmented revolve side wires must reverse with the face ([#1369](https://github.com/andymai/brepkit/issues/1369)) ([fe645a4](https://github.com/andymai/brepkit/commit/fe645a44bd278e9bc3934cb892b6ee66c7842cd0))

## [2.129.1](https://github.com/andymai/brepkit/compare/v2.129.0...v2.129.1) (2026-08-05)


### Bug Fixes

* **operations:** analytic revolve rim senses must account for face reversal ([#1367](https://github.com/andymai/brepkit/issues/1367)) ([53c9063](https://github.com/andymai/brepkit/commit/53c90631d4d2544bf9a8dcc4de023c97ad18e766))

## [2.129.0](https://github.com/andymai/brepkit/compare/v2.128.34...v2.129.0) (2026-08-05)


### Features

* **operations:** expose shell orientation consistency in solid validation ([#1365](https://github.com/andymai/brepkit/issues/1365)) ([fa06b86](https://github.com/andymai/brepkit/commit/fa06b860b55a4d28f24c8c25c2ce23600b869b6f))

## [2.128.34](https://github.com/andymai/brepkit/compare/v2.128.33...v2.128.34) (2026-08-05)


### Bug Fixes

* **math:** CDT edge recovery must not claim success without the edge ([#1362](https://github.com/andymai/brepkit/issues/1362)) ([a878bad](https://github.com/andymai/brepkit/commit/a878bad644b2ce18b95247cb414ed2d9fd94ad5f))

## [2.128.33](https://github.com/andymai/brepkit/compare/v2.128.32...v2.128.33) (2026-08-05)


### Bug Fixes

* **algo:** within-rank SD dedup must not drop a cross-shell coincident face ([#1360](https://github.com/andymai/brepkit/issues/1360)) ([5997727](https://github.com/andymai/brepkit/commit/599772784bc20583ba974282c7f2c807b12d1fbc))

## [2.128.32](https://github.com/andymai/brepkit/compare/v2.128.31...v2.128.32) (2026-08-05)


### Bug Fixes

* **algo:** re-cast grazed cardinal rays when clean rays unanimously disagree ([#1357](https://github.com/andymai/brepkit/issues/1357)) ([2f10967](https://github.com/andymai/brepkit/commit/2f1096716e683ce949b74fe5f5066702ff3e0407))

## [2.128.31](https://github.com/andymai/brepkit/compare/v2.128.30...v2.128.31) (2026-08-05)


### Bug Fixes

* **algo:** expand NURBS boundary images so coaxial revolve cuts split ([#1352](https://github.com/andymai/brepkit/issues/1352)) ([6e2a55d](https://github.com/andymai/brepkit/commit/6e2a55d316bb0e880c8755a7fd35f00e2cf1a915))

## [2.128.30](https://github.com/andymai/brepkit/compare/v2.128.29...v2.128.30) (2026-08-05)


### Bug Fixes

* **algo:** clip sections to true NURBS boundary arcs, perf-safe ([#1343](https://github.com/andymai/brepkit/issues/1343)) ([c465e90](https://github.com/andymai/brepkit/commit/c465e90c3031587cb43af77435a1763f0b53f2ff))

## [2.128.29](https://github.com/andymai/brepkit/compare/v2.128.28...v2.128.29) (2026-08-04)


### Bug Fixes

* **shell:** emit the chamfer strip a swallowed corner fillet collapses to ([#1324](https://github.com/andymai/brepkit/issues/1324)) ([b7f4cd3](https://github.com/andymai/brepkit/commit/b7f4cd3dfad683fe5f3756addc60da8fc108b80e))

## [2.128.28](https://github.com/andymai/brepkit/compare/v2.128.27...v2.128.28) (2026-08-04)


### Bug Fixes

* **blend:** use the material wedge half-angle in the analytic plane fillet ([#1321](https://github.com/andymai/brepkit/issues/1321)) ([b516ed4](https://github.com/andymai/brepkit/commit/b516ed4381ba9cf010e946119bb5d0f3fd7b6bfe))

## [2.128.27](https://github.com/andymai/brepkit/compare/v2.128.26...v2.128.27) (2026-08-04)


### Bug Fixes

* **blend:** fill concave edges on the correct side of the analytic fillet ([#1319](https://github.com/andymai/brepkit/issues/1319)) ([b0d6ed7](https://github.com/andymai/brepkit/commit/b0d6ed7e8cf11d4cfbb0735a3b651a90a458d0ce))

## [2.128.26](https://github.com/andymai/brepkit/compare/v2.128.25...v2.128.26) (2026-08-04)


### Bug Fixes

* **blend:** material-oriented chamfer contacts on concave edges ([#1312](https://github.com/andymai/brepkit/issues/1312)) ([4996331](https://github.com/andymai/brepkit/commit/499633177f707feec95bc0b4fd8aba1409a1238e))

## [2.128.25](https://github.com/andymai/brepkit/compare/v2.128.24...v2.128.25) (2026-08-04)


### Bug Fixes

* **blend:** notch end caps with the fillet end cross-section arcs ([#1309](https://github.com/andymai/brepkit/issues/1309)) ([453a7be](https://github.com/andymai/brepkit/commit/453a7be9cd63a2f1e238f9a6c598eb0cfe98eed1))

## [2.128.24](https://github.com/andymai/brepkit/compare/v2.128.23...v2.128.24) (2026-08-04)


### Bug Fixes

* **blend:** thread chamfer trims into shared contact edges ([#1307](https://github.com/andymai/brepkit/issues/1307)) ([243db8f](https://github.com/andymai/brepkit/commit/243db8fa884945fc15ae27beee20b3414e1d3b2e))

## [2.128.23](https://github.com/andymai/brepkit/compare/v2.128.22...v2.128.23) (2026-08-04)


### Bug Fixes

* **blend:** reuse trimmer contact edges in the v2 blend face ([#1305](https://github.com/andymai/brepkit/issues/1305)) ([cc34788](https://github.com/andymai/brepkit/commit/cc34788f0911cedf3d06ca1b8c528aedeaa0a75e))

## [2.128.22](https://github.com/andymai/brepkit/compare/v2.128.21...v2.128.22) (2026-08-04)


### Bug Fixes

* **algo:** close the kumiko lattice band fuse ([#1302](https://github.com/andymai/brepkit/issues/1302)) ([719585c](https://github.com/andymai/brepkit/commit/719585c9264f20c3aa3262f5934a496c215ef0e0))

## [2.128.21](https://github.com/andymai/brepkit/compare/v2.128.20...v2.128.21) (2026-08-04)


### Bug Fixes

* **algo:** analytic torus arm for the ray-cast classifier ([#1300](https://github.com/andymai/brepkit/issues/1300)) ([8c0c530](https://github.com/andymai/brepkit/commit/8c0c530a74b248fc1d1623601c20be584576b5af))

## [2.128.20](https://github.com/andymai/brepkit/compare/v2.128.19...v2.128.20) (2026-08-04)


### Bug Fixes

* **algo:** unify cross-solver junction anchors in the kumiko lattice fuse ([#1284](https://github.com/andymai/brepkit/issues/1284)) ([0a7837e](https://github.com/andymai/brepkit/commit/0a7837ecf8b7ab73f046df5aa7fe3a38fa53679a))

## [2.128.19](https://github.com/andymai/brepkit/compare/v2.128.18...v2.128.19) (2026-08-04)


### Bug Fixes

* **algo:** keep exact operand geometry through arrangement emission and welds ([#1277](https://github.com/andymai/brepkit/issues/1277)) ([dd152bd](https://github.com/andymai/brepkit/commit/dd152bd6f057cb18408dcab24e924b9ef840cb86))

## [2.128.18](https://github.com/andymai/brepkit/compare/v2.128.17...v2.128.18) (2026-08-03)


### Bug Fixes

* **algo:** line splits return the foot; pin the weld-band contract ([#1272](https://github.com/andymai/brepkit/issues/1272)) ([56de1ee](https://github.com/andymai/brepkit/commit/56de1ee7e9bf3d716167d77e1e71300bd33f95b6))

## [2.128.17](https://github.com/andymai/brepkit/compare/v2.128.16...v2.128.17) (2026-08-03)


### Bug Fixes

* **algo:** weld-scale boundary anchoring for line splits ([#1270](https://github.com/andymai/brepkit/issues/1270)) ([5fbb836](https://github.com/andymai/brepkit/commit/5fbb83612b5fc714fe9c3aa1399f20d95888a724))

## [2.128.16](https://github.com/andymai/brepkit/compare/v2.128.15...v2.128.16) (2026-08-03)


### Bug Fixes

* **algo:** exact polygon clip for plane-plane lines in the FF prefilter ([#1267](https://github.com/andymai/brepkit/issues/1267)) ([c9847a4](https://github.com/andymai/brepkit/commit/c9847a44e968a0c0d751c4c4502502d490b0f871))

## [2.128.15](https://github.com/andymai/brepkit/compare/v2.128.14...v2.128.15) (2026-08-03)


### Bug Fixes

* **operations:** per-face tessellation and classification of wavy-band faces ([#1265](https://github.com/andymai/brepkit/issues/1265)) ([458d0f7](https://github.com/andymai/brepkit/commit/458d0f72276743b78c7443bce5dbcd972be23fd6))

## [2.128.14](https://github.com/andymai/brepkit/compare/v2.128.13...v2.128.14) (2026-08-03)


### Bug Fixes

* **algo:** emit ellipse section arcs in sub-π spans ([#1262](https://github.com/andymai/brepkit/issues/1262)) ([f427b46](https://github.com/andymai/brepkit/commit/f427b46a84afb97eba9181484024fe1a2aefd2bc))

## [2.128.13](https://github.com/andymai/brepkit/compare/v2.128.12...v2.128.13) (2026-08-03)


### Bug Fixes

* **algo:** close the circle-outside cone∪box fuse (winding-chain band splitting) ([#1259](https://github.com/andymai/brepkit/issues/1259)) ([4ac422d](https://github.com/andymai/brepkit/commit/4ac422d81e44bbdeeeaca8a8e17bdf4bc32a689f))

## [2.128.12](https://github.com/andymai/brepkit/compare/v2.128.11...v2.128.12) (2026-08-03)


### Bug Fixes

* **algo:** close the 2-tangency quadric-box fuse (parallel half-arc sections) ([#1257](https://github.com/andymai/brepkit/issues/1257)) ([b468fcc](https://github.com/andymai/brepkit/commit/b468fccdc7183549c5ea22d228531b27f85bc365))

## [2.128.11](https://github.com/andymai/brepkit/compare/v2.128.10...v2.128.11) (2026-08-03)


### Bug Fixes

* **algo:** close the quadric-box inscribed-rim fuse (4-tangency cone/cylinder ∪ box) ([#1254](https://github.com/andymai/brepkit/issues/1254)) ([20f2d44](https://github.com/andymai/brepkit/commit/20f2d447ce432855bc772619fb48fe105fc07d1a))

## [2.128.10](https://github.com/andymai/brepkit/compare/v2.128.9...v2.128.10) (2026-08-03)


### Performance

* **operations:** short-circuit disjoint Cut to a target copy ([#1252](https://github.com/andymai/brepkit/issues/1252)) ([47ef2cb](https://github.com/andymai/brepkit/commit/47ef2cbf6afb04f8274d7d4b6b3b6f1d77061625))

## [2.128.9](https://github.com/andymai/brepkit/compare/v2.128.8...v2.128.9) (2026-08-02)


### Performance

* **fillet:** stop tessellating every face to check for degeneracy ([#1248](https://github.com/andymai/brepkit/issues/1248)) ([73a4c2c](https://github.com/andymai/brepkit/commit/73a4c2cefa253bae9133c07b872412c9be9f33bf))

## [2.128.8](https://github.com/andymai/brepkit/compare/v2.128.7...v2.128.8) (2026-08-02)


### Bug Fixes

* **operations:** collapse a shell fillet the thickness swallows to a sharp corner ([#1243](https://github.com/andymai/brepkit/issues/1243)) ([dea642f](https://github.com/andymai/brepkit/commit/dea642fb745a6825864310919607c38905705e9c))

## [2.128.7](https://github.com/andymai/brepkit/compare/v2.128.6...v2.128.7) (2026-07-30)


### Bug Fixes

* **operations:** accept multi-region booleans with rotated or ring pieces ([#1239](https://github.com/andymai/brepkit/issues/1239)) ([c35c99a](https://github.com/andymai/brepkit/commit/c35c99af840ef7d341fea37e217d1a6b768feb31))

## [2.128.6](https://github.com/andymai/brepkit/compare/v2.128.5...v2.128.6) (2026-07-26)


### Bug Fixes

* **operations:** normalize segmented revolve orientation ([#1237](https://github.com/andymai/brepkit/issues/1237)) ([cd7bc32](https://github.com/andymai/brepkit/commit/cd7bc3260d9babf2b9e48150fb6b8f8bfabfc444))

## [2.128.5](https://github.com/andymai/brepkit/compare/v2.128.4...v2.128.5) (2026-07-25)


### Bug Fixes

* **algo:** clip straight FF sections to the mutual AABB exactly ([#1224](https://github.com/andymai/brepkit/issues/1224)) ([84e445b](https://github.com/andymai/brepkit/commit/84e445b236c5f1e7868d89666b5de85546eb16e2))

## [2.128.4](https://github.com/andymai/brepkit/compare/v2.128.3...v2.128.4) (2026-07-24)


### Bug Fixes

* **operations:** tessellate nested inner wires by even-odd nesting depth ([#1212](https://github.com/andymai/brepkit/issues/1212)) ([8126072](https://github.com/andymai/brepkit/commit/8126072ccd0ff5add6eeb409a0506ac6397fb375))

## [2.128.3](https://github.com/andymai/brepkit/compare/v2.128.2...v2.128.3) (2026-07-24)


### Bug Fixes

* **algo:** classify thin coincident-band ring by absolute-nudge probe ([#1209](https://github.com/andymai/brepkit/issues/1209)) ([0e09413](https://github.com/andymai/brepkit/commit/0e09413d5e3f4c8e7c037fbee66bff32cb88ba90))

## [2.128.2](https://github.com/andymai/brepkit/compare/v2.128.1...v2.128.2) (2026-07-24)


### Bug Fixes

* **operations:** guard fuse_cluster against empty input ([#1207](https://github.com/andymai/brepkit/issues/1207)) ([4625701](https://github.com/andymai/brepkit/commit/4625701129b132bbeb8f51c8526f12f2e0f2b009))

## [2.128.1](https://github.com/andymai/brepkit/compare/v2.128.0...v2.128.1) (2026-07-24)


### Performance

* **operations:** fuse_all uses the N-way fuse for connected clusters ([#1205](https://github.com/andymai/brepkit/issues/1205)) ([59c7dec](https://github.com/andymai/brepkit/commit/59c7decbe929ace9d44e17765b3aa96755f802a2))

## [2.128.0](https://github.com/andymai/brepkit/compare/v2.127.33...v2.128.0) (2026-07-24)


### Features

* N-way GFA fuse — 3.9x faster kumiko compound_cut ([#1202](https://github.com/andymai/brepkit/issues/1202)) ([679f9de](https://github.com/andymai/brepkit/commit/679f9de5bb58bf42cdafa872eb90e6065829471a))

## [2.127.33](https://github.com/andymai/brepkit/compare/v2.127.32...v2.127.33) (2026-07-24)


### Performance

* **algo:** reject coplanar-but-disjoint SD pairs with an oriented box ([#1200](https://github.com/andymai/brepkit/issues/1200)) ([6e28fce](https://github.com/andymai/brepkit/commit/6e28fce6832276bbb1e842e2eaaa888860897bd8))

## [2.127.32](https://github.com/andymai/brepkit/compare/v2.127.31...v2.127.32) (2026-07-24)


### Performance

* **operations:** batch compound_cut when the tools form one cluster ([#1198](https://github.com/andymai/brepkit/issues/1198)) ([a795086](https://github.com/andymai/brepkit/commit/a79508646899b472a4e79091de0f8b0e96a7c717))

## [2.127.31](https://github.com/andymai/brepkit/compare/v2.127.30...v2.127.31) (2026-07-23)


### Bug Fixes

* **algo:** assemble the label-tab attach fuse analytically ([#1194](https://github.com/andymai/brepkit/issues/1194)) ([c775c0e](https://github.com/andymai/brepkit/commit/c775c0e6bddf6a8d03127c6de0278dc0a117f4db))

## [2.127.30](https://github.com/andymai/brepkit/compare/v2.127.29...v2.127.30) (2026-07-23)


### Bug Fixes

* **operations:** hard-fail free boundary edges in the strict boolean gate ([#1192](https://github.com/andymai/brepkit/issues/1192)) ([69fd392](https://github.com/andymai/brepkit/commit/69fd392066f6d342ee4b5570ded2ac1ae9f4df0b))

## [2.127.29](https://github.com/andymai/brepkit/compare/v2.127.28...v2.127.29) (2026-07-23)


### Bug Fixes

* **algo:** prefer deeper interior samples on plane faces ([#1189](https://github.com/andymai/brepkit/issues/1189)) ([03c0a9a](https://github.com/andymai/brepkit/commit/03c0a9aa9559b7714d82eade829cf39f825264c7))

## [2.127.28](https://github.com/andymai/brepkit/compare/v2.127.27...v2.127.28) (2026-07-22)


### Bug Fixes

* **algo:** excise out-and-back spurs and slit faces before assembly ([#1187](https://github.com/andymai/brepkit/issues/1187)) ([83ca006](https://github.com/andymai/brepkit/commit/83ca006154e0d0b9f7ae1bf108dc6a30aae0f33e))

## [2.127.27](https://github.com/andymai/brepkit/compare/v2.127.26...v2.127.27) (2026-07-22)


### Bug Fixes

* **algo:** never attach a hole to its own reversed-twin outline ([#1185](https://github.com/andymai/brepkit/issues/1185)) ([9bf9d1f](https://github.com/andymai/brepkit/commit/9bf9d1f30f3e4a71cc03c9331d9b5a79448ed8b2))

## [2.127.26](https://github.com/andymai/brepkit/compare/v2.127.25...v2.127.26) (2026-07-22)


### Bug Fixes

* **geometry:** document the per-segment span invariant on arc conversion ([#1183](https://github.com/andymai/brepkit/issues/1183)) ([cd8b757](https://github.com/andymai/brepkit/commit/cd8b7576a2ad466693727abca7d9a6716e16e905))

## [2.127.25](https://github.com/andymai/brepkit/compare/v2.127.24...v2.127.25) (2026-07-22)


### Bug Fixes

* **algo:** SD midpoint discriminator + sector rescue for under-split periodic strips ([#1178](https://github.com/andymai/brepkit/issues/1178)) ([2c18ac7](https://github.com/andymai/brepkit/commit/2c18ac79e7c93f8e11bcaa0a31c61b29b375575d))

## [2.127.24](https://github.com/andymai/brepkit/compare/v2.127.23...v2.127.24) (2026-07-22)


### Bug Fixes

* **algo:** keep chord crossings at a closed rim's seam angle ([#1176](https://github.com/andymai/brepkit/issues/1176)) ([b7abf6b](https://github.com/andymai/brepkit/commit/b7abf6bbd72298e3e6ce434b66a798fa53b57033))

## [2.127.23](https://github.com/andymai/brepkit/compare/v2.127.22...v2.127.23) (2026-07-22)


### Bug Fixes

* **algo:** drop boundary-collinear line sections on plane faces ([#1174](https://github.com/andymai/brepkit/issues/1174)) ([f39e843](https://github.com/andymai/brepkit/commit/f39e8430f28b2659e4224619789277c85703e1d5))

## [2.127.22](https://github.com/andymai/brepkit/compare/v2.127.21...v2.127.22) (2026-07-22)


### Bug Fixes

* **algo:** skip point-tangency sections instead of aborting the boolean ([#1172](https://github.com/andymai/brepkit/issues/1172)) ([1105412](https://github.com/andymai/brepkit/commit/11054124f54e3692ca1fd07e090e7fb52e405d41))

## [2.127.21](https://github.com/andymai/brepkit/compare/v2.127.20...v2.127.21) (2026-07-22)


### Performance

* **operations:** cluster-batch overlapping compound_cut tools ([#1170](https://github.com/andymai/brepkit/issues/1170)) ([c577faa](https://github.com/andymai/brepkit/commit/c577faab5c02c5dacb4aab6257f426e5c9afee8b))

## [2.127.20](https://github.com/andymai/brepkit/compare/v2.127.19...v2.127.20) (2026-07-22)


### Bug Fixes

* **algo:** gate EF-IN pave blocks on surface deviation vs chord ([#1168](https://github.com/andymai/brepkit/issues/1168)) ([0535912](https://github.com/andymai/brepkit/commit/0535912c844f3d11e2e6a6885eb0238d5c60f8d6))

## [2.127.19](https://github.com/andymai/brepkit/compare/v2.127.18...v2.127.19) (2026-07-22)


### Bug Fixes

* **algo:** refine closed circle rims at mate-partition vertices in assembly ([#1166](https://github.com/andymai/brepkit/issues/1166)) ([d222c85](https://github.com/andymai/brepkit/commit/d222c85cf90632c20122910cdb3daf5e08f85980))

## [2.127.18](https://github.com/andymai/brepkit/compare/v2.127.17...v2.127.18) (2026-07-22)


### Performance

* **operations:** batch pairwise-disjoint compound_cut tools into one cut ([#1164](https://github.com/andymai/brepkit/issues/1164)) ([7c7a49f](https://github.com/andymai/brepkit/commit/7c7a49ffb781b3361b939a3f2f9681d04d1bf1b9))

## [2.127.17](https://github.com/andymai/brepkit/compare/v2.127.16...v2.127.17) (2026-07-22)


### Bug Fixes

* **operations:** imprint grazing edge contacts in the mesh boolean co-refinement ([#1162](https://github.com/andymai/brepkit/issues/1162)) ([8eafbe0](https://github.com/andymai/brepkit/commit/8eafbe0966ef3ff3526cf15f8cdf4f4f198ea825))

## [2.127.16](https://github.com/andymai/brepkit/compare/v2.127.15...v2.127.16) (2026-07-22)


### Performance

* **algo:** batch edge sampler for the same-domain polygon builders ([#1160](https://github.com/andymai/brepkit/issues/1160)) ([b517d4f](https://github.com/andymai/brepkit/commit/b517d4fca52269806eff552460c266f66130fa50))

## [2.127.15](https://github.com/andymai/brepkit/compare/v2.127.14...v2.127.15) (2026-07-21)


### Performance

* **algo:** hoist the NURBS section domain out of the split-finder eval loop ([#1158](https://github.com/andymai/brepkit/issues/1158)) ([51d7d8f](https://github.com/andymai/brepkit/commit/51d7d8f9965ebe213895b6a2352ed3135a0258f1))

## [2.127.14](https://github.com/andymai/brepkit/compare/v2.127.13...v2.127.14) (2026-07-21)


### Bug Fixes

* **algo:** arc-true hole-promotion containment on plane faces ([#1156](https://github.com/andymai/brepkit/issues/1156)) ([936c007](https://github.com/andymai/brepkit/commit/936c0073ab8556f621dbd439c67a5f46a7e3b358))

## [2.127.13](https://github.com/andymai/brepkit/compare/v2.127.12...v2.127.13) (2026-07-21)


### Bug Fixes

* **operations:** admit Intersect to the multi-region acceptance gate ([#1154](https://github.com/andymai/brepkit/issues/1154)) ([5345412](https://github.com/andymai/brepkit/commit/5345412600776fbaf8273c1e3f725688989aac21))

## [2.127.12](https://github.com/andymai/brepkit/compare/v2.127.11...v2.127.12) (2026-07-21)


### Bug Fixes

* **algo:** trace full-period cylinder partitions with the seam-glued DCEL ([#1152](https://github.com/andymai/brepkit/issues/1152)) ([f253b52](https://github.com/andymai/brepkit/commit/f253b52ad6cb5db7e3f94de1ee4651acd52c8fd3))

## [2.127.11](https://github.com/andymai/brepkit/compare/v2.127.10...v2.127.11) (2026-07-21)


### Bug Fixes

* **algo:** split ellipse sections with the shorter-arc convention on both twins ([#1150](https://github.com/andymai/brepkit/issues/1150)) ([a5e35d3](https://github.com/andymai/brepkit/commit/a5e35d36b8252a9cc737963b6eccb19e8e96b62b))

## [2.127.10](https://github.com/andymai/brepkit/compare/v2.127.9...v2.127.10) (2026-07-21)


### Bug Fixes

* **algo:** trim closed-section windows against the margin-free face window ([#1148](https://github.com/andymai/brepkit/issues/1148)) ([bd8cfb9](https://github.com/andymai/brepkit/commit/bd8cfb965c1fe826e84989e8af00072bd49663bf))

## [2.127.9](https://github.com/andymai/brepkit/compare/v2.127.8...v2.127.9) (2026-07-21)


### Bug Fixes

* **algo:** never silently drop a non-trivial open growth shell ([#1146](https://github.com/andymai/brepkit/issues/1146)) ([8326473](https://github.com/andymai/brepkit/commit/83264739a97dbb5d98563aae9029374c278db732))

## [2.127.8](https://github.com/andymai/brepkit/compare/v2.127.7...v2.127.8) (2026-07-21)


### Bug Fixes

* **algo:** emit every in-face window of a closed section curve ([#1144](https://github.com/andymai/brepkit/issues/1144)) ([b2f062e](https://github.com/andymai/brepkit/commit/b2f062efb4b2c04df10cb6ca308743d89c3838ad))

## [2.127.7](https://github.com/andymai/brepkit/compare/v2.127.6...v2.127.7) (2026-07-21)


### Bug Fixes

* **algo:** sample a closed rim circle's full period in the line-clip polygon ([#1142](https://github.com/andymai/brepkit/issues/1142)) ([f50ac30](https://github.com/andymai/brepkit/commit/f50ac308888fad9c6ab9974a74bd9f90ff5013bd))

## [2.127.6](https://github.com/andymai/brepkit/compare/v2.127.5...v2.127.6) (2026-07-21)


### Bug Fixes

* **algo:** split grand-tour cylinder loops at pinch vertices ([#1140](https://github.com/andymai/brepkit/issues/1140)) ([3221f79](https://github.com/andymai/brepkit/commit/3221f7978347c2d375829dd619b49a521fbc4472))

## [2.127.5](https://github.com/andymai/brepkit/compare/v2.127.4...v2.127.5) (2026-07-21)


### Bug Fixes

* **operations:** fold a multi-component fuse tool in piece by piece ([#1138](https://github.com/andymai/brepkit/issues/1138)) ([f5ef4df](https://github.com/andymai/brepkit/commit/f5ef4df7f3490bdfb993e3024c1220409c7282b6))

## [2.127.4](https://github.com/andymai/brepkit/compare/v2.127.3...v2.127.4) (2026-07-21)


### Bug Fixes

* **algo:** rescue corner-window cone-cylinder sections and accept multi-piece fuses ([#1136](https://github.com/andymai/brepkit/issues/1136)) ([8d626c7](https://github.com/andymai/brepkit/commit/8d626c74e46c118800ac826e7ce8cc4ed04a93bd))

## [2.127.3](https://github.com/andymai/brepkit/compare/v2.127.2...v2.127.3) (2026-07-20)


### Bug Fixes

* **heal:** revert a unify pass that would orphan edges ([#1131](https://github.com/andymai/brepkit/issues/1131)) ([dd47ed2](https://github.com/andymai/brepkit/commit/dd47ed29ffa2b520de99981de0223e35198a3226))

## [2.127.2](https://github.com/andymai/brepkit/compare/v2.127.1...v2.127.2) (2026-07-20)


### Bug Fixes

* **heal:** stop unify_same_domain discarding closed-curve boundary loops ([#1129](https://github.com/andymai/brepkit/issues/1129)) ([d9a0400](https://github.com/andymai/brepkit/commit/d9a0400b8101152ce1fa8bc21f60f1691bcb6d0f))

## [2.127.1](https://github.com/andymai/brepkit/compare/v2.127.0...v2.127.1) (2026-07-19)


### Bug Fixes

* **operations:** apply the hole correction in the multi-region boolean gate ([#1127](https://github.com/andymai/brepkit/issues/1127)) ([3f8d1c2](https://github.com/andymai/brepkit/commit/3f8d1c2d7fee700181a678010e5de68c9cb067c1))

## [2.127.0](https://github.com/andymai/brepkit/compare/v2.126.22...v2.127.0) (2026-07-19)


### Features

* **math:** solve parallel-axis cone × cylinder in closed form ([#1125](https://github.com/andymai/brepkit/issues/1125)) ([8dd92c4](https://github.com/andymai/brepkit/commit/8dd92c47453437f700bebd8bad7e852550719d9f))

## [2.126.22](https://github.com/andymai/brepkit/compare/v2.126.21...v2.126.22) (2026-07-19)


### Bug Fixes

* **algo:** anchor closed-rim splits at the edge's own start angle ([#1123](https://github.com/andymai/brepkit/issues/1123)) ([6dc0388](https://github.com/andymai/brepkit/commit/6dc03885deb64240bb0ae2ead1c2146aa8c5228b))

## [2.126.21](https://github.com/andymai/brepkit/compare/v2.126.20...v2.126.21) (2026-07-19)


### Bug Fixes

* **algo:** drop cap circles emerging inside holes; gate salvage early ([#1121](https://github.com/andymai/brepkit/issues/1121)) ([2599a0d](https://github.com/andymai/brepkit/commit/2599a0d4e68fa86d2792f208d14a32659d16a171))

## [2.126.20](https://github.com/andymai/brepkit/compare/v2.126.19...v2.126.20) (2026-07-19)


### Bug Fixes

* **algo:** salvage closed-circle cap sections in the planar face splitter ([#1119](https://github.com/andymai/brepkit/issues/1119)) ([79a82f0](https://github.com/andymai/brepkit/commit/79a82f05041fa0d5f306cf9875badebd5e6ee791))

## [2.126.19](https://github.com/andymai/brepkit/compare/v2.126.18...v2.126.19) (2026-07-18)


### Bug Fixes

* **tessellate:** keep self-intersecting planar caps watertight via fan fallback ([#1117](https://github.com/andymai/brepkit/issues/1117)) ([54aa016](https://github.com/andymai/brepkit/commit/54aa016771e1a64c6a5b492d31c48ebb8ca258e7))

## [2.126.18](https://github.com/andymai/brepkit/compare/v2.126.17...v2.126.18) (2026-07-18)


### Bug Fixes

* **algo:** split co-endpoint lens arc in disc-chord split (funnel watertight) ([#1114](https://github.com/andymai/brepkit/issues/1114)) ([f8c46fa](https://github.com/andymai/brepkit/commit/f8c46fa47829ad9b8b67035f106be51f0834226d))

## [2.126.17](https://github.com/andymai/brepkit/compare/v2.126.16...v2.126.17) (2026-07-18)


### Bug Fixes

* **algo:** cylinder-band arrangement rescue for partial-overlap pocket cuts ([#1112](https://github.com/andymai/brepkit/issues/1112)) ([28569d6](https://github.com/andymai/brepkit/commit/28569d668edb5587a038040b12acf4ae9a99a84d))

## [2.126.16](https://github.com/andymai/brepkit/compare/v2.126.15...v2.126.16) (2026-07-18)


### Bug Fixes

* **algo:** split circle-boundary disc faces cut by chords ([#1109](https://github.com/andymai/brepkit/issues/1109)) ([8574739](https://github.com/andymai/brepkit/commit/85747395e443c089bb74882bba1d60fb529544b6))

## [2.126.15](https://github.com/andymai/brepkit/compare/v2.126.14...v2.126.15) (2026-07-17)


### Bug Fixes

* **algo:** trim plane-cone circle sections to exact boundary-crossing arcs ([#1106](https://github.com/andymai/brepkit/issues/1106)) ([5bf9534](https://github.com/andymai/brepkit/commit/5bf95348773bad782e3182b7d503ff1fd492787e))

## [2.126.14](https://github.com/andymai/brepkit/compare/v2.126.13...v2.126.14) (2026-07-17)


### Bug Fixes

* **algo:** merge overlapping deepened wall openings in the internal-loops splitter ([#1104](https://github.com/andymai/brepkit/issues/1104)) ([ac46c58](https://github.com/andymai/brepkit/commit/ac46c583649d85f303d98e7dcfef67780cf1255d))

## [2.126.13](https://github.com/andymai/brepkit/compare/v2.126.12...v2.126.13) (2026-07-17)


### Bug Fixes

* **algo:** clip curved-face sections to the outer region (deepened-notch stranded rim) ([#1102](https://github.com/andymai/brepkit/issues/1102)) ([f0f8e0e](https://github.com/andymai/brepkit/commit/f0f8e0e1911924effce9b9f73e060fccfdfc48b6))

## [2.126.12](https://github.com/andymai/brepkit/compare/v2.126.11...v2.126.12) (2026-07-17)


### Bug Fixes

* **algo:** accept reversed NURBS sub-spans and run lens interior search as a last resort ([#1099](https://github.com/andymai/brepkit/issues/1099)) ([95b899a](https://github.com/andymai/brepkit/commit/95b899ad2077e58e916a25cb627cb2b252887238))

## [2.126.11](https://github.com/andymai/brepkit/compare/v2.126.10...v2.126.11) (2026-07-17)


### Bug Fixes

* **topology:** trim NURBS edge domains to validated forward endpoint sub-spans ([#1097](https://github.com/andymai/brepkit/issues/1097)) ([c3575af](https://github.com/andymai/brepkit/commit/c3575af0d02263d954db772a4095494a7ba25e1e))

## [2.126.10](https://github.com/andymai/brepkit/compare/v2.126.9...v2.126.10) (2026-07-17)


### Bug Fixes

* **algo:** split marched-NURBS boundary edges at neighbor partition anchors ([#1094](https://github.com/andymai/brepkit/issues/1094)) ([a991f79](https://github.com/andymai/brepkit/commit/a991f79ea71e0f60dfcf2d23b4f202dc50448854))

## [2.126.9](https://github.com/andymai/brepkit/compare/v2.126.8...v2.126.9) (2026-07-17)


### Bug Fixes

* **algo:** true line-arc crossings and slit-free region emission in the planar arrangement ([#1092](https://github.com/andymai/brepkit/issues/1092)) ([5902a82](https://github.com/andymai/brepkit/commit/5902a821c29ac7b72ad277bfa011bf21f4452619))

## [2.126.8](https://github.com/andymai/brepkit/compare/v2.126.7...v2.126.8) (2026-07-17)


### Bug Fixes

* **algo:** weld section endpoints onto line interiors; widen arrangement on-plane band ([#1090](https://github.com/andymai/brepkit/issues/1090)) ([5801702](https://github.com/andymai/brepkit/commit/5801702d9c2569e10c3163788a9049f0ac0b62c2))

## [2.126.7](https://github.com/andymai/brepkit/compare/v2.126.6...v2.126.7) (2026-07-17)


### Bug Fixes

* **algo:** re-vote ray-cast classification when all cardinal rays graze degenerate structure ([#1088](https://github.com/andymai/brepkit/issues/1088)) ([c89739e](https://github.com/andymai/brepkit/commit/c89739e14630962951fd9e0b41f60398a1bd13f3))

## [2.126.6](https://github.com/andymai/brepkit/compare/v2.126.5...v2.126.6) (2026-07-17)


### Bug Fixes

* **algo:** four section-machinery gaps behind the snap-slot hole-cut fallback ([#1085](https://github.com/andymai/brepkit/issues/1085)) ([de23c25](https://github.com/andymai/brepkit/commit/de23c2528d71191d3c714f772ccfb52af836c88e))

## [2.126.5](https://github.com/andymai/brepkit/compare/v2.126.4...v2.126.5) (2026-07-16)


### Bug Fixes

* **algo:** keep the completed socket-junction disc when its traced loop samples degenerate ([#1082](https://github.com/andymai/brepkit/issues/1082)) ([c5fc0cd](https://github.com/andymai/brepkit/commit/c5fc0cd2d897fa790f66c9298babe2a9cf437392))
* **operations:** recognize spline-encoded profile edges before extruding walls ([#1080](https://github.com/andymai/brepkit/issues/1080)) ([d1a1c08](https://github.com/andymai/brepkit/commit/d1a1c08a8583cbac4a229a31f8c05a0d63cebe44))

## [2.126.4](https://github.com/andymai/brepkit/compare/v2.126.3...v2.126.4) (2026-07-16)


### Bug Fixes

* **algo:** dovetail tangency caps, compound relief cuts, and the fit-offset groove-mouth sliver family ([#1078](https://github.com/andymai/brepkit/issues/1078)) ([59cad4d](https://github.com/andymai/brepkit/commit/59cad4d661df0439b1c99045fed17e16b29788e4))

## [2.126.3](https://github.com/andymai/brepkit/compare/v2.126.2...v2.126.3) (2026-07-16)


### Bug Fixes

* **algo:** seam-edge flush pocket cut drops the entire slab top ([#1076](https://github.com/andymai/brepkit/issues/1076)) ([4505072](https://github.com/andymai/brepkit/commit/45050725d08925e23e0a35120296d4c548e4bedf))

## [2.126.2](https://github.com/andymai/brepkit/compare/v2.126.1...v2.126.2) (2026-07-10)


### Bug Fixes

* **algo:** make plane-plane FF section clipping robust to collinear boundary edges ([#1069](https://github.com/andymai/brepkit/issues/1069)) ([c9626ea](https://github.com/andymai/brepkit/commit/c9626ea7ac66bcea8de12c06cb5b8c52eaa640c4))

## [2.126.1](https://github.com/andymai/brepkit/compare/v2.126.0...v2.126.1) (2026-07-10)


### Bug Fixes

* **check,operations:** classify trimmed-torus bands correctly ([#1068](https://github.com/andymai/brepkit/issues/1068)) ([6e21bdf](https://github.com/andymai/brepkit/commit/6e21bdfab809f4d54288a5678aed398b1e2cfeac))

## [2.126.0](https://github.com/andymai/brepkit/compare/v2.125.2...v2.126.0) (2026-07-10)


### Features

* **operations:** merge analytic revolve segments — apex cone, annulus caps, partial-turn torus ([#1062](https://github.com/andymai/brepkit/issues/1062)) ([8b783b7](https://github.com/andymai/brepkit/commit/8b783b78e5721a63a894e82c6ea0413b69b674ae))


### Bug Fixes

* **algo:** close the dovetail tongue-relief cut family ([#1063](https://github.com/andymai/brepkit/issues/1063)) ([a633c5f](https://github.com/andymai/brepkit/commit/a633c5fc947315c7a4fe69b03672b22beff84412))

## [2.125.2](https://github.com/andymai/brepkit/compare/v2.125.1...v2.125.2) (2026-07-10)


### Bug Fixes

* **operations:** make mesh-boolean fallback output conforming and manifold ([#1061](https://github.com/andymai/brepkit/issues/1061)) ([5011607](https://github.com/andymai/brepkit/commit/5011607dfdb1b142005b532627d944287bbdd67b))

## [2.125.1](https://github.com/andymai/brepkit/compare/v2.125.0...v2.125.1) (2026-07-10)


### Bug Fixes

* **blend:** propagate trimmer edge splits into neighbor face wires ([#1060](https://github.com/andymai/brepkit/issues/1060)) ([f44d487](https://github.com/andymai/brepkit/commit/f44d487a9bf4615fdc34e62a60961dfca5fceac2))

## [2.125.0](https://github.com/andymai/brepkit/compare/v2.124.13...v2.125.0) (2026-07-10)


### Features

* **wasm:** capture panic text for post-poison diagnosis ([#1059](https://github.com/andymai/brepkit/issues/1059)) ([4fe072f](https://github.com/andymai/brepkit/commit/4fe072fc086c3ebc2094b24c13e715884b2baf89))

## [2.124.13](https://github.com/andymai/brepkit/compare/v2.124.12...v2.124.13) (2026-07-08)


### Bug Fixes

* **operations:** route trivial operand pairs around the evolution GFA path ([#1057](https://github.com/andymai/brepkit/issues/1057)) ([d2a98fc](https://github.com/andymai/brepkit/commit/d2a98fcd5f2b4b43b706b35681ca247433303382))

## [2.124.12](https://github.com/andymai/brepkit/compare/v2.124.11...v2.124.12) (2026-07-08)


### Bug Fixes

* **algo:** close dovetail corner-clip intersect chord/arc lens ([#1054](https://github.com/andymai/brepkit/issues/1054)) ([bb9b1c9](https://github.com/andymai/brepkit/commit/bb9b1c9248ea701c6d60895dac914810b294702c))

## [2.124.11](https://github.com/andymai/brepkit/compare/v2.124.10...v2.124.11) (2026-07-08)


### Bug Fixes

* **math,algo:** exact tangential intersections at socket-outline wall tangencies ([#1051](https://github.com/andymai/brepkit/issues/1051)) ([190419a](https://github.com/andymai/brepkit/commit/190419ae8d55a10bbc04c4146246549235ca27f7))

## [2.124.10](https://github.com/andymai/brepkit/compare/v2.124.9...v2.124.10) (2026-07-08)


### Bug Fixes

* **algo:** orientation-safe interior points for plane sub-faces ([#1049](https://github.com/andymai/brepkit/issues/1049)) ([90d0c6a](https://github.com/andymai/brepkit/commit/90d0c6a8beac14e8b5a2e3c6c15e2b938bfa2c01))

## [2.124.9](https://github.com/andymai/brepkit/compare/v2.124.8...v2.124.9) (2026-07-08)


### Bug Fixes

* **operations:** curve-preserving loft for sketch arcs and downward stacks ([#1045](https://github.com/andymai/brepkit/issues/1045)) ([c8d644b](https://github.com/andymai/brepkit/commit/c8d644b3137bf1c821b510f4719008c2c5eb77ec))

## [2.124.8](https://github.com/andymai/brepkit/compare/v2.124.7...v2.124.8) (2026-07-08)


### Bug Fixes

* **algo:** resolve disconnected section loops in the planar arrangement splitter ([#1043](https://github.com/andymai/brepkit/issues/1043)) ([7522187](https://github.com/andymai/brepkit/commit/75221875982746a3c2a7ccdf0181a08136d3682d))

## [2.124.7](https://github.com/andymai/brepkit/compare/v2.124.6...v2.124.7) (2026-07-08)


### Bug Fixes

* **algo:** normalize inner-wire winding at the face splitter entrance ([#1041](https://github.com/andymai/brepkit/issues/1041)) ([0a77a63](https://github.com/andymai/brepkit/commit/0a77a6346016a2b194d662c47b49b9354693cc06))

## [2.124.6](https://github.com/andymai/brepkit/compare/v2.124.5...v2.124.6) (2026-07-07)


### Bug Fixes

* **algo:** decide planar hole nesting from the whole loop boundary ([#1039](https://github.com/andymai/brepkit/issues/1039)) ([c709987](https://github.com/andymai/brepkit/commit/c709987ab100e8c50d62ba5cf81b99e16f84f841))

## [2.124.5](https://github.com/andymai/brepkit/compare/v2.124.4...v2.124.5) (2026-07-07)


### Bug Fixes

* **algo:** arc-true hole polygons for the region classifier seed search ([#1037](https://github.com/andymai/brepkit/issues/1037)) ([43bda38](https://github.com/andymai/brepkit/commit/43bda38c8876379ee2596cbba7457fa29f35f876))

## [2.124.4](https://github.com/andymai/brepkit/compare/v2.124.3...v2.124.4) (2026-07-07)


### Bug Fixes

* **algo:** drop boundary-re-tracing sections and weave straight NURBS hole rims ([#1035](https://github.com/andymai/brepkit/issues/1035)) ([0132c1e](https://github.com/andymai/brepkit/commit/0132c1e8d6b25125077645559cca9e55876fdd77))

## [2.124.3](https://github.com/andymai/brepkit/compare/v2.124.2...v2.124.3) (2026-07-07)


### Bug Fixes

* **algo:** scale the EF endpoint-contact window by crossing angle ([#1033](https://github.com/andymai/brepkit/issues/1033)) ([b6e21e5](https://github.com/andymai/brepkit/commit/b6e21e5d37d7a2769cea35011d85ca0db7256e02))

## [2.124.2](https://github.com/andymai/brepkit/compare/v2.124.1...v2.124.2) (2026-07-07)


### Bug Fixes

* **algo:** toggle orientation of flipped cut tool faces, reject open hole shells ([#1030](https://github.com/andymai/brepkit/issues/1030)) ([a20df55](https://github.com/andymai/brepkit/commit/a20df5536da8a7dda1a49c9ecc892e8271480e73))
* **operations:** watertight, parity-density tessellation for cylinder/cone bands ([#1029](https://github.com/andymai/brepkit/issues/1029)) ([e209d0c](https://github.com/andymai/brepkit/commit/e209d0cf3555b6cc4f0d18b13628156fc9670db9))

## [2.124.1](https://github.com/andymai/brepkit/compare/v2.124.0...v2.124.1) (2026-07-02)


### Bug Fixes

* **deps:** upgrade quick-xml to 0.41 for RUSTSEC-2026-0194/0195 ([#1024](https://github.com/andymai/brepkit/issues/1024)) ([262676d](https://github.com/andymai/brepkit/commit/262676d5e280a8dbf0947bac8fb6d9f0fd6f0aba))

## [2.124.0](https://github.com/andymai/brepkit/compare/v2.123.0...v2.124.0) (2026-06-26)


### Features

* **render:** compute-shader quadric mesher for cylinders (M2) ([#1017](https://github.com/andymai/brepkit/issues/1017)) ([cf1dc6e](https://github.com/andymai/brepkit/commit/cf1dc6e0c6c845f8e43f1f5a28e44bb936f3f5a1))

## [2.123.0](https://github.com/andymai/brepkit/compare/v2.122.0...v2.123.0) (2026-06-26)


### Features

* **render:** interactive viewer — orbit, pan, zoom, click-to-pick (M1.5) ([#1016](https://github.com/andymai/brepkit/issues/1016)) ([362d8a7](https://github.com/andymai/brepkit/commit/362d8a71c2edffb8d39d10404b4fdbcf01e169c6))

## [2.122.0](https://github.com/andymai/brepkit/compare/v2.121.0...v2.122.0) (2026-06-26)


### Features

* **render:** brepkit-render M1 — offscreen wgpu renderer ([#1013](https://github.com/andymai/brepkit/issues/1013)) ([f7d3000](https://github.com/andymai/brepkit/commit/f7d30008e660d233acbd0727eeaa9f12c3f96c99))

## [2.121.0](https://github.com/andymai/brepkit/compare/v2.120.7...v2.121.0) (2026-06-26)


### Features

* **operations:** recover analytic surfaces of revolution + exact volume ([#1012](https://github.com/andymai/brepkit/issues/1012)) ([45c1375](https://github.com/andymai/brepkit/commit/45c1375881609a08edd6cdf906066954b3c58797))

## [2.120.7](https://github.com/andymai/brepkit/compare/v2.120.6...v2.120.7) (2026-06-26)


### Bug Fixes

* **algo:** close torus−box boolean analytically (plane×torus seam + toroidal band) ([#1010](https://github.com/andymai/brepkit/issues/1010)) ([ead6f71](https://github.com/andymai/brepkit/commit/ead6f717904265047b3af89b9871d8b5d9828444))

## [2.120.6](https://github.com/andymai/brepkit/compare/v2.120.5...v2.120.6) (2026-06-26)


### Bug Fixes

* **algo:** assemble perpendicular cyl∪cyl Fuse analytically ([#1008](https://github.com/andymai/brepkit/issues/1008)) ([0dadfc9](https://github.com/andymai/brepkit/commit/0dadfc9d982bf59243eb2495c94d8737a76fba13))

## [2.120.5](https://github.com/andymai/brepkit/compare/v2.120.4...v2.120.5) (2026-06-25)


### Bug Fixes

* **operations:** close box∩sphere boolean analytically (seam split + collar render/volume) ([#1006](https://github.com/andymai/brepkit/issues/1006)) ([6b4e781](https://github.com/andymai/brepkit/commit/6b4e781988f377a3decc5b5c441f95a955bd13d7))

## [2.120.4](https://github.com/andymai/brepkit/compare/v2.120.3...v2.120.4) (2026-06-25)


### Bug Fixes

* **algo:** bound sphere/torus faces by surface extent in boolean broad-phase ([#1003](https://github.com/andymai/brepkit/issues/1003)) ([e034ed0](https://github.com/andymai/brepkit/commit/e034ed0013a8c01c779647b9a7f9b690e243a7ca))
* **operations:** assemble and render sphere−cyl Cut analytically ([#1005](https://github.com/andymai/brepkit/issues/1005)) ([78887da](https://github.com/andymai/brepkit/commit/78887da7756da191be667986daad745ec4a16372))

## [2.120.3](https://github.com/andymai/brepkit/compare/v2.120.2...v2.120.3) (2026-06-25)


### Bug Fixes

* **offset:** restrict torus-wire rebuild to full untrimmed torus faces ([#1001](https://github.com/andymai/brepkit/issues/1001)) ([2a8d97d](https://github.com/andymai/brepkit/commit/2a8d97dc1e2fae79c5960b135dc41657c9ec1d67))

## [2.120.2](https://github.com/andymai/brepkit/compare/v2.120.1...v2.120.2) (2026-06-25)


### Bug Fixes

* **offset:** assemble torus offsets analytically (doubly-periodic seam wire) ([#999](https://github.com/andymai/brepkit/issues/999)) ([6327ebe](https://github.com/andymai/brepkit/commit/6327ebe977f9d7a12ef0b503422bca20a085b811))

## [2.120.1](https://github.com/andymai/brepkit/compare/v2.120.0...v2.120.1) (2026-06-25)


### Bug Fixes

* **algo:** keep cylinder slot-cut analytic (closed-circle section AABB) ([#997](https://github.com/andymai/brepkit/issues/997)) ([c53af2f](https://github.com/andymai/brepkit/commit/c53af2f637bf7d93c1c3039157294547c93cf41a))

## [2.120.0](https://github.com/andymai/brepkit/compare/v2.119.3...v2.120.0) (2026-06-24)


### Features

* **operations:** non-planar profiles in smooth, options, and multi-section sweeps ([#988](https://github.com/andymai/brepkit/issues/988)) ([2f4cec5](https://github.com/andymai/brepkit/commit/2f4cec5d9afce16e9d701c03d4963c82fe829e4d))


### Performance

* **algo:** make Cut producing many holes near-linear ([#987](https://github.com/andymai/brepkit/issues/987)) ([#990](https://github.com/andymai/brepkit/issues/990)) ([f0bb20f](https://github.com/andymai/brepkit/commit/f0bb20fe1a60ed151e3d12ddaa49d48f65e26f74))

## [2.119.3](https://github.com/andymai/brepkit/compare/v2.119.2...v2.119.3) (2026-06-23)


### Bug Fixes

* **operations:** sweep profiles perpendicular to the path regardless of orientation ([#985](https://github.com/andymai/brepkit/issues/985)) ([7c8c96b](https://github.com/andymai/brepkit/commit/7c8c96b4f0c5a23c55ca4e9cc18273efd3fd9783))

## [2.119.2](https://github.com/andymai/brepkit/compare/v2.119.1...v2.119.2) (2026-06-23)


### Performance

* **operations:** keep disjoint flat-faced solids out of fuse_all's boolean groups ([#982](https://github.com/andymai/brepkit/issues/982)) ([c60aa9a](https://github.com/andymai/brepkit/commit/c60aa9accebff2329b4aea29b091921a2751628d))

## [2.119.1](https://github.com/andymai/brepkit/compare/v2.119.0...v2.119.1) (2026-06-23)


### Bug Fixes

* **operations:** correct sweep_smooth side-face rails and orientation ([#981](https://github.com/andymai/brepkit/issues/981)) ([b59cb64](https://github.com/andymai/brepkit/commit/b59cb640ed2f9c93b956a161eed7c99d6e901a50))

## [2.119.0](https://github.com/andymai/brepkit/compare/v2.118.0...v2.119.0) (2026-06-23)


### Features

* **operations:** support non-planar profiles in revolve ([#979](https://github.com/andymai/brepkit/issues/979)) ([4c708ad](https://github.com/andymai/brepkit/commit/4c708ad6671432f8ba8f2ed2777d0dbad24a7b3d))

## [2.118.0](https://github.com/andymai/brepkit/compare/v2.117.0...v2.118.0) (2026-06-23)


### Features

* **operations:** support non-planar profiles in sweep and pipe ([#976](https://github.com/andymai/brepkit/issues/976)) ([67cdd5e](https://github.com/andymai/brepkit/commit/67cdd5e9c4acb18289a09043c4281cc18118c7dc))

## [2.117.0](https://github.com/andymai/brepkit/compare/v2.116.1...v2.117.0) (2026-06-23)


### Features

* **operations:** support non-planar profiles in loft ([#974](https://github.com/andymai/brepkit/issues/974)) ([2f1b11d](https://github.com/andymai/brepkit/commit/2f1b11de32a0e17f100ab4a9ad62097508007523))

## [2.116.1](https://github.com/andymai/brepkit/compare/v2.116.0...v2.116.1) (2026-06-23)


### Bug Fixes

* **fillet:** round a cylinder rim into an exact quarter-torus ([#967](https://github.com/andymai/brepkit/issues/967)) ([#972](https://github.com/andymai/brepkit/issues/972)) ([3d17fb8](https://github.com/andymai/brepkit/commit/3d17fb838a4230c3aeeab2af15f3d52256d5ffdc))
* **operations:** exact analytic volume for revolved circular and line profiles ([#968](https://github.com/andymai/brepkit/issues/968)) ([#970](https://github.com/andymai/brepkit/issues/970)) ([830a633](https://github.com/andymai/brepkit/commit/830a633fc19dc9ead0b6230242018affa6b0f30f))
* **operations:** exact analytic volume for swept circles and extruded circular holes ([#969](https://github.com/andymai/brepkit/issues/969)) ([a0f2f10](https://github.com/andymai/brepkit/commit/a0f2f10074949189b92df6aab8a12d055229a4e2)), closes [#965](https://github.com/andymai/brepkit/issues/965) [#966](https://github.com/andymai/brepkit/issues/966)

## [2.116.0](https://github.com/andymai/brepkit/compare/v2.115.9...v2.116.0) (2026-06-23)


### Features

* **algo:** faithful shape-evolution via GFA face provenance ([#962](https://github.com/andymai/brepkit/issues/962)) ([267fedf](https://github.com/andymai/brepkit/commit/267fedf486f0e2ac2df808e885b93f51223d7167)), closes [#863](https://github.com/andymai/brepkit/issues/863)

## [2.115.9](https://github.com/andymai/brepkit/compare/v2.115.8...v2.115.9) (2026-06-23)


### Bug Fixes

* **measure:** clamp volume tessellation deflection for accurate curved-face volume ([#959](https://github.com/andymai/brepkit/issues/959)) ([a41d03b](https://github.com/andymai/brepkit/commit/a41d03b22d90da6966f0c8fe8b72611080b87ea0))

## [2.115.8](https://github.com/andymai/brepkit/compare/v2.115.7...v2.115.8) (2026-06-22)


### Bug Fixes

* **tessellate:** honor angularTolerance in meshEdges/meshEdgesAll ([#953](https://github.com/andymai/brepkit/issues/953)) ([5962901](https://github.com/andymai/brepkit/commit/5962901cdf90e107bc2af48c0b7988874c1ddb08))

## [2.115.7](https://github.com/andymai/brepkit/compare/v2.115.6...v2.115.7) (2026-06-22)


### Bug Fixes

* **algo:** preserve untouched holes in the holed-cap arrangement split ([#950](https://github.com/andymai/brepkit/issues/950)) ([b0b3144](https://github.com/andymai/brepkit/commit/b0b314433b016d9d6fe436b485d29c1a926aec07))

## [2.115.6](https://github.com/andymai/brepkit/compare/v2.115.5...v2.115.6) (2026-06-22)


### Bug Fixes

* **algo:** coincident-coplanar classification for clipped-away corner wedges ([#948](https://github.com/andymai/brepkit/issues/948)) ([1b16e32](https://github.com/andymai/brepkit/commit/1b16e32a6ac63aabe6ea1644a38f46f30c78da92))

## [2.115.5](https://github.com/andymai/brepkit/compare/v2.115.4...v2.115.5) (2026-06-22)


### Bug Fixes

* **algo:** orient partial-overlap cap wire by Newell normal ([#946](https://github.com/andymai/brepkit/issues/946)) ([fffa034](https://github.com/andymai/brepkit/commit/fffa03410de9f4931d239ebc379299924799c9ee))

## [2.115.4](https://github.com/andymai/brepkit/compare/v2.115.3...v2.115.4) (2026-06-21)


### Bug Fixes

* **algo:** synthesize cap for partial coplanar same-domain overlap (compartmented bin) ([#944](https://github.com/andymai/brepkit/issues/944)) ([9328e9c](https://github.com/andymai/brepkit/commit/9328e9cda7f3e4d2a46fb93a8935e2e9cf50e90b))

## [2.115.3](https://github.com/andymai/brepkit/compare/v2.115.2...v2.115.3) (2026-06-21)


### Bug Fixes

* **algo,operations:** coincident-contact Intersect classifier + flatten normal fixes ([#941](https://github.com/andymai/brepkit/issues/941)) ([7a202d6](https://github.com/andymai/brepkit/commit/7a202d6fe7c2e7c543a873bd7775ee5416aa3cbd))

## [2.115.2](https://github.com/andymai/brepkit/compare/v2.115.1...v2.115.2) (2026-06-21)


### Bug Fixes

* **algo:** drop doubled faces in solid assembly (baseplate dovetail groove cut) ([#938](https://github.com/andymai/brepkit/issues/938)) ([5f1e89b](https://github.com/andymai/brepkit/commit/5f1e89b6a370211d1a137601c4fb0d304426219a))

## [2.115.1](https://github.com/andymai/brepkit/compare/v2.115.0...v2.115.1) (2026-06-20)


### Bug Fixes

* **math:** bounded oblique plane-cone conic (was unbounded both-nappe sweep) ([#936](https://github.com/andymai/brepkit/issues/936)) ([f1efd8e](https://github.com/andymai/brepkit/commit/f1efd8e3d849ae78f989fc168c869e45dd110ee6))

## [2.115.0](https://github.com/andymai/brepkit/compare/v2.114.20...v2.115.0) (2026-06-20)


### Features

* **wasm:** add fuseAll binding (batched balanced fuse + disjoint-merge) ([#934](https://github.com/andymai/brepkit/issues/934)) ([33c2cfc](https://github.com/andymai/brepkit/commit/33c2cfc0982a4f00f169c238df70b7e06ca9ff7f))

## [2.114.20](https://github.com/andymai/brepkit/compare/v2.114.19...v2.114.20) (2026-06-20)


### Bug Fixes

* **operations:** reverse periodic-curve parameterization for reversed extrude edges ([#932](https://github.com/andymai/brepkit/issues/932)) ([cf4935e](https://github.com/andymai/brepkit/commit/cf4935ec40dd443e7b035d37786afb52e215ec1f))

## [2.114.19](https://github.com/andymai/brepkit/compare/v2.114.18...v2.114.19) (2026-06-20)


### Bug Fixes

* **operations:** extrude elliptical-arc edge over the trimmed arc, not the full ellipse ([#869](https://github.com/andymai/brepkit/issues/869)) ([#930](https://github.com/andymai/brepkit/issues/930)) ([70535b9](https://github.com/andymai/brepkit/commit/70535b9795de4132d383bf85a3c2874f53d83c64))

## [2.114.18](https://github.com/andymai/brepkit/compare/v2.114.17...v2.114.18) (2026-06-20)


### Bug Fixes

* **algo:** require real containment in dedup_collinear_sections (honeycomb cap watertight) ([#928](https://github.com/andymai/brepkit/issues/928)) ([f772f86](https://github.com/andymai/brepkit/commit/f772f86e4093ef5129a926c99625f3ec53074d3e))

## [2.114.17](https://github.com/andymai/brepkit/compare/v2.114.16...v2.114.17) (2026-06-20)


### Performance

* **algo:** spatial-hash the builder's O(N²) collinear-split + same-domain passes ([#926](https://github.com/andymai/brepkit/issues/926)) ([5b48f0f](https://github.com/andymai/brepkit/commit/5b48f0f48fb343e5952a6ded13ffcbbbdb584124))

## [2.114.16](https://github.com/andymai/brepkit/compare/v2.114.15...v2.114.16) (2026-06-20)


### Bug Fixes

* **algo:** keep minuend wall for opposite-oriented coincident Cut pair ([#923](https://github.com/andymai/brepkit/issues/923)) ([57fd0b5](https://github.com/andymai/brepkit/commit/57fd0b5cc168966abeb35ed58501a8c6e9974b09))

## [2.114.15](https://github.com/andymai/brepkit/compare/v2.114.14...v2.114.15) (2026-06-19)


### Bug Fixes

* **algo:** split holed planar cap whose cut bridges material between holes ([#921](https://github.com/andymai/brepkit/issues/921)) ([09455d0](https://github.com/andymai/brepkit/commit/09455d0b3c338e5ea3a9116aa8d6463301acca40))

## [2.114.14](https://github.com/andymai/brepkit/compare/v2.114.13...v2.114.14) (2026-06-19)


### Bug Fixes

* **algo:** base EF containment margin on curved boundary edges only ([#919](https://github.com/andymai/brepkit/issues/919)) ([8ae47cc](https://github.com/andymai/brepkit/commit/8ae47cc007914e60fb8c47abfe62622788364ca8))

## [2.114.13](https://github.com/andymai/brepkit/compare/v2.114.12...v2.114.13) (2026-06-19)


### Bug Fixes

* **algo:** keep convex boundary arcs whole in plane arrangement (2×2 compartments+scoop fuse) ([#917](https://github.com/andymai/brepkit/issues/917)) ([47259d9](https://github.com/andymai/brepkit/commit/47259d90539afd5b6d0431dd4df8a2309b283d3f))

## [2.114.12](https://github.com/andymai/brepkit/compare/v2.114.11...v2.114.12) (2026-06-19)


### Bug Fixes

* **algo:** drop zero-span degenerate curve sections + arena-serialization tooling (3×3 lip fuse) ([#915](https://github.com/andymai/brepkit/issues/915)) ([db470de](https://github.com/andymai/brepkit/commit/db470de8280191557b10c7b563d9eb438cc3fd67))

## [2.114.11](https://github.com/andymai/brepkit/compare/v2.114.10...v2.114.11) (2026-06-19)


### Bug Fixes

* **algo:** coaxial cylinder/cone same-domain overlap (3×3 lip fuse + mismatched segmentation) ([#913](https://github.com/andymai/brepkit/issues/913)) ([e1a0e56](https://github.com/andymai/brepkit/commit/e1a0e56d7ddba07dc1262d17a8774001847c0070))

## [2.114.10](https://github.com/andymai/brepkit/compare/v2.114.9...v2.114.10) (2026-06-18)


### Bug Fixes

* **algo:** drop redundant hole-retrace + degenerate arc sections (non-square lip fuse) ([#911](https://github.com/andymai/brepkit/issues/911)) ([0a2f25a](https://github.com/andymai/brepkit/commit/0a2f25a60d60be90e0ab03269157258b50b8f0db))

## [2.114.9](https://github.com/andymai/brepkit/compare/v2.114.8...v2.114.9) (2026-06-18)


### Bug Fixes

* **algo:** keep exact section endpoints on flush-face FF clip (stacking-lip fuse) ([#909](https://github.com/andymai/brepkit/issues/909)) ([766af79](https://github.com/andymai/brepkit/commit/766af79d9142ad2e21c6f16072b409d9e1f7618f))

## [2.114.8](https://github.com/andymai/brepkit/compare/v2.114.7...v2.114.8) (2026-06-18)


### Bug Fixes

* **algo:** order-independent coincident-face selection in fuse ([#907](https://github.com/andymai/brepkit/issues/907)) ([c638c26](https://github.com/andymai/brepkit/commit/c638c262b857d783fd22f7ba89de47fab8724d9e))

## [2.114.7](https://github.com/andymai/brepkit/compare/v2.114.6...v2.114.7) (2026-06-18)


### Bug Fixes

* **algo:** trim coplanar sections to face boundaries + recognise flat NURBS (scoop fuse) ([#905](https://github.com/andymai/brepkit/issues/905)) ([b46141f](https://github.com/andymai/brepkit/commit/b46141f59b4b42792160c29f46c6ab46d2636527))

## [2.114.6](https://github.com/andymai/brepkit/compare/v2.114.5...v2.114.6) (2026-06-18)


### Bug Fixes

* **algo:** arc-aware planar arrangement for rounded U-notch wall cuts ([#903](https://github.com/andymai/brepkit/issues/903)) ([94aa1b7](https://github.com/andymai/brepkit/commit/94aa1b7dddcc4e02fd9feed65df2a67d210182ea))

## [2.114.5](https://github.com/andymai/brepkit/compare/v2.114.4...v2.114.5) (2026-06-18)


### Bug Fixes

* **algo:** deterministic interior-point classification + collinear-disjoint section dedup ([#901](https://github.com/andymai/brepkit/issues/901)) ([1607637](https://github.com/andymai/brepkit/commit/160763784037408a388b353bf91e9f204ee696da))

## [2.114.4](https://github.com/andymai/brepkit/compare/v2.114.3...v2.114.4) (2026-06-18)


### Bug Fixes

* **algo:** split shelled-wall notch side faces via planar arrangement ([#899](https://github.com/andymai/brepkit/issues/899)) ([59c055e](https://github.com/andymai/brepkit/commit/59c055e1234297029e951d0950612da9e15ae27e))

## [2.114.3](https://github.com/andymai/brepkit/compare/v2.114.2...v2.114.3) (2026-06-17)


### Bug Fixes

* **algo:** detect partial-overlap coincident faces in same-domain pass ([#895](https://github.com/andymai/brepkit/issues/895)) ([e65de65](https://github.com/andymai/brepkit/commit/e65de6527f9b29020039b603fb0c2149137d5596))

## [2.114.2](https://github.com/andymai/brepkit/compare/v2.114.1...v2.114.2) (2026-06-17)


### Performance

* **operations:** short-circuit disjoint Fuse to a cheap shell merge ([#893](https://github.com/andymai/brepkit/issues/893)) ([66e52fd](https://github.com/andymai/brepkit/commit/66e52fdac840bedd74584ab2f647f29c62c1f26e))

## [2.114.1](https://github.com/andymai/brepkit/compare/v2.114.0...v2.114.1) (2026-06-17)


### Bug Fixes

* **algo:** correct interior-point displacement for multi-hole frame faces ([#891](https://github.com/andymai/brepkit/issues/891)) ([22d64e0](https://github.com/andymai/brepkit/commit/22d64e015986d8b48a49a626f24a279d0623f20e))

## [2.114.0](https://github.com/andymai/brepkit/compare/v2.113.7...v2.114.0) (2026-06-17)


### Features

* **math:** add robust 2D polygon boolean (union/intersection/difference) ([#889](https://github.com/andymai/brepkit/issues/889)) ([8e4f0d4](https://github.com/andymai/brepkit/commit/8e4f0d475664c8e4d3ceb5f204d9189242bc1487))

## [2.113.7](https://github.com/andymai/brepkit/compare/v2.113.6...v2.113.7) (2026-06-17)


### Performance

* **operations:** memoize boolean post-processing traversals + cut-fragmentation root-cause report ([#885](https://github.com/andymai/brepkit/issues/885)) ([85d2b03](https://github.com/andymai/brepkit/commit/85d2b03842d50c03e594a5ad9f818bb93973f07e))
* **tessellate:** skip curvature floor for constant-curvature circular faces ([#886](https://github.com/andymai/brepkit/issues/886)) ([c3fa8a7](https://github.com/andymai/brepkit/commit/c3fa8a73e0595996c4463f836e5cc34a9beda9e4))

## [2.113.6](https://github.com/andymai/brepkit/compare/v2.113.5...v2.113.6) (2026-06-17)


### Performance

* **algo:** broad-phase culls + analytic line-circle in GFA pave-filler ([#881](https://github.com/andymai/brepkit/issues/881)) ([d4813a6](https://github.com/andymai/brepkit/commit/d4813a65d959b94bcd3f6c87f34e586ae6975539))

## [2.113.5](https://github.com/andymai/brepkit/compare/v2.113.4...v2.113.5) (2026-06-17)


### Bug Fixes

* **algo:** treat near-collinear wire-builder junctions as continuations ([#879](https://github.com/andymai/brepkit/issues/879)) ([87d30f4](https://github.com/andymai/brepkit/commit/87d30f44ee6ed600e44e4fa8113ba2fc5a3ee683))
* **operations:** preserve corner arcs on cylindrical fillet pass-through faces (gridfinity 26/26) ([#878](https://github.com/andymai/brepkit/issues/878)) ([ec5f66f](https://github.com/andymai/brepkit/commit/ec5f66fbf83dadf45f1165d28d24c24bd8f94a8d))

## [2.113.4](https://github.com/andymai/brepkit/compare/v2.113.3...v2.113.4) (2026-06-17)


### Bug Fixes

* **algo:** orient solids by surface normal so extrude-down operands fuse (baseplate dovetail hang) ([#875](https://github.com/andymai/brepkit/issues/875)) ([8f1981d](https://github.com/andymai/brepkit/commit/8f1981db9ab0082fa54c2d6f905041cde1fb92f0))

## [2.113.3](https://github.com/andymai/brepkit/compare/v2.113.2...v2.113.3) (2026-06-17)


### Bug Fixes

* **operations:** close arc-runout corners in rolling-ball fillet ([#873](https://github.com/andymai/brepkit/issues/873)) ([bea3e89](https://github.com/andymai/brepkit/commit/bea3e89582213036382f6bf75529dc55cf7c1dae))

## [2.113.2](https://github.com/andymai/brepkit/compare/v2.113.1...v2.113.2) (2026-06-16)


### Bug Fixes

* **algo:** analytic gridfinity bin — multi-section loft, coaxial cone cut, shelled-lip fuse ([#871](https://github.com/andymai/brepkit/issues/871)) ([1544e4c](https://github.com/andymai/brepkit/commit/1544e4c6550c0af042a5fd29d16812bbc6eac82a))

## [2.113.1](https://github.com/andymai/brepkit/compare/v2.113.0...v2.113.1) (2026-06-16)


### Bug Fixes

* **algo:** weld near-coincident vertices in solid assembly ([#859](https://github.com/andymai/brepkit/issues/859)) ([877ca43](https://github.com/andymai/brepkit/commit/877ca433c1867d93e2468fc7914614a5cc0d6060))

## [2.113.0](https://github.com/andymai/brepkit/compare/v2.112.1...v2.113.0) (2026-06-16)


### Features

* **topology:** add make_ellipse_arc trimmed-ellipse-arc constructor + wasm export ([#865](https://github.com/andymai/brepkit/issues/865)) ([e1a7e71](https://github.com/andymai/brepkit/commit/e1a7e7134d0e282da553e71b22613c5fa2f453d9))


### Bug Fixes

* **section:** collapse coincident section curves so sphere slices aren't degenerate ([#864](https://github.com/andymai/brepkit/issues/864)) ([ec98f09](https://github.com/andymai/brepkit/commit/ec98f09d5a82519cd6c44a99f56d45f9b2d1fe09))

## [2.112.1](https://github.com/andymai/brepkit/compare/v2.112.0...v2.112.1) (2026-06-15)


### Bug Fixes

* **sweep:** densify long spine spans so non-square sweeps don't overshoot ([#854](https://github.com/andymai/brepkit/issues/854)) ([1330de8](https://github.com/andymai/brepkit/commit/1330de84082f449d999d95a93092dc3ef84e4d0f))

## [2.112.0](https://github.com/andymai/brepkit/compare/v2.111.1...v2.112.0) (2026-06-15)


### Features

* **heal:** implement duplicate-face removal in the fix pipeline ([#849](https://github.com/andymai/brepkit/issues/849)) ([fa06bb4](https://github.com/andymai/brepkit/commit/fa06bb4dbc0b76ebb6ca42bc60628c562ccae610))

## [2.111.1](https://github.com/andymai/brepkit/compare/v2.111.0...v2.111.1) (2026-06-15)


### Bug Fixes

* **fillet:** watertight rolling-ball fillet of two edges sharing a corner ([#842](https://github.com/andymai/brepkit/issues/842)) ([2548611](https://github.com/andymai/brepkit/commit/2548611180ada9c730a0f3657cfb703f0ea59d4c)), closes [#841](https://github.com/andymai/brepkit/issues/841)

## [2.111.0](https://github.com/andymai/brepkit/compare/v2.110.0...v2.111.0) (2026-06-15)


### Features

* **fillet:** round NURBS-blend-adjacent edges via the fillet binding ([#839](https://github.com/andymai/brepkit/issues/839)) ([d4a46ea](https://github.com/andymai/brepkit/commit/d4a46ea53a7b9a11e750d4a04fcc3f4ac4765a4b))

## [2.110.0](https://github.com/andymai/brepkit/compare/v2.109.2...v2.110.0) (2026-06-15)


### Features

* **fillet:** watertight fillet of edges adjacent to a NURBS blend face ([#837](https://github.com/andymai/brepkit/issues/837)) ([2cde8f5](https://github.com/andymai/brepkit/commit/2cde8f55d58c3318d9e527032bb0a1ef3727f73f))

## [2.109.2](https://github.com/andymai/brepkit/compare/v2.109.1...v2.109.2) (2026-06-15)


### Bug Fixes

* **blend:** build circular-arc blend surface for any section count ([#835](https://github.com/andymai/brepkit/issues/835)) ([ef06ec7](https://github.com/andymai/brepkit/commit/ef06ec7811701b4b2abfafd7941905860d6df566))

## [2.109.1](https://github.com/andymai/brepkit/compare/v2.109.0...v2.109.1) (2026-06-15)


### Bug Fixes

* **review:** address skipped review on [#828](https://github.com/andymai/brepkit/issues/828) + [#830](https://github.com/andymai/brepkit/issues/830) ([#832](https://github.com/andymai/brepkit/issues/832)) ([18fc3d6](https://github.com/andymai/brepkit/commit/18fc3d6ae3b5873b69e784094300ab618fa21aa8))

## [2.109.0](https://github.com/andymai/brepkit/compare/v2.108.0...v2.109.0) (2026-06-15)


### Features

* **operations:** edge projection with hidden-line removal ([#815](https://github.com/andymai/brepkit/issues/815)) ([#830](https://github.com/andymai/brepkit/issues/830)) ([7d6cfd5](https://github.com/andymai/brepkit/commit/7d6cfd5b7f8fcc36757a40b261f99a7c517dc1f9))

## [2.108.0](https://github.com/andymai/brepkit/compare/v2.107.0...v2.108.0) (2026-06-15)


### Features

* **operations:** convex Minkowski sum of two solids ([#815](https://github.com/andymai/brepkit/issues/815)) ([#828](https://github.com/andymai/brepkit/issues/828)) ([488c3d9](https://github.com/andymai/brepkit/commit/488c3d94b16bd3df2df7d2943920ddb1152ada50))

## [2.107.0](https://github.com/andymai/brepkit/compare/v2.106.0...v2.107.0) (2026-06-15)


### Features

* **sweep:** native multi-section sweep with RMF frame transport ([#814](https://github.com/andymai/brepkit/issues/814)) ([#825](https://github.com/andymai/brepkit/issues/825)) ([ec76f16](https://github.com/andymai/brepkit/commit/ec76f16a1594ce1b387ce3048490abb0f72b72db))

## [2.106.0](https://github.com/andymai/brepkit/compare/v2.105.2...v2.106.0) (2026-06-15)


### Features

* **wasm:** add filletWithEvolution face-provenance tracking ([#815](https://github.com/andymai/brepkit/issues/815)) ([#822](https://github.com/andymai/brepkit/issues/822)) ([d4cac8c](https://github.com/andymai/brepkit/commit/d4cac8c75e81baf6b368ab664e5be2757c0c7842))

## [2.105.2](https://github.com/andymai/brepkit/compare/v2.105.1...v2.105.2) (2026-06-15)


### Bug Fixes

* **fillet:** skip edges bordering NURBS blend faces instead of emitting garbage ([#813](https://github.com/andymai/brepkit/issues/813)) ([#821](https://github.com/andymai/brepkit/issues/821)) ([bc13671](https://github.com/andymai/brepkit/commit/bc13671ebf904e8bfb77530529a21f087c524f0d))

## [2.105.1](https://github.com/andymai/brepkit/compare/v2.105.0...v2.105.1) (2026-06-15)


### Bug Fixes

* **geometry:** recognize circular NURBS arcs as CIRCLE ([#816](https://github.com/andymai/brepkit/issues/816)) ([#819](https://github.com/andymai/brepkit/issues/819)) ([8571527](https://github.com/andymai/brepkit/commit/8571527d338dc8e7478a048ab8c31dba7eb55eb5))

## [2.105.0](https://github.com/andymai/brepkit/compare/v2.104.2...v2.105.0) (2026-06-15)


### Features

* **wasm:** add binary tessellateSolidGrouped (packed buffers, no JSON) ([#817](https://github.com/andymai/brepkit/issues/817)) ([574aa9a](https://github.com/andymai/brepkit/commit/574aa9a6fd587bf5d731d9c884a820d101abed4a))

## [2.104.2](https://github.com/andymai/brepkit/compare/v2.104.1...v2.104.2) (2026-06-14)


### Bug Fixes

* **boolean:** strip out-and-back wire spurs from fused faces ([#801](https://github.com/andymai/brepkit/issues/801)) ([#811](https://github.com/andymai/brepkit/issues/811)) ([841661c](https://github.com/andymai/brepkit/commit/841661cd54f111610421926517caed34c53451c4))

## [2.104.1](https://github.com/andymai/brepkit/compare/v2.104.0...v2.104.1) (2026-06-14)


### Bug Fixes

* **tessellate:** build drilled-hole cylinder/cone bands from shared rim vertices ([#696](https://github.com/andymai/brepkit/issues/696)) ([#809](https://github.com/andymai/brepkit/issues/809)) ([4a7337b](https://github.com/andymai/brepkit/commit/4a7337b1ff6cb2a119d46b48ca538e3fd52fd47f))

## [2.104.0](https://github.com/andymai/brepkit/compare/v2.103.2...v2.104.0) (2026-06-14)


### Features

* **wasm:** add getSolidShells to enumerate a solid's shells ([#805](https://github.com/andymai/brepkit/issues/805)) ([880771e](https://github.com/andymai/brepkit/commit/880771e9bdeaa6ed16aae138037e8a2f06950901)), closes [#802](https://github.com/andymai/brepkit/issues/802)

## [2.103.2](https://github.com/andymai/brepkit/compare/v2.103.1...v2.103.2) (2026-06-14)


### Bug Fixes

* cone/torus curved-boolean bugs (volume integration + contained-cut) + parity corpus ([#803](https://github.com/andymai/brepkit/issues/803)) ([8c903f2](https://github.com/andymai/brepkit/commit/8c903f20e40ccba2669428edabc01160a3a1e463))

## [2.103.1](https://github.com/andymai/brepkit/compare/v2.103.0...v2.103.1) (2026-06-14)


### Bug Fixes

* **algo:** sample concave face interiors via point-in-polygon (thin-shell fuse) ([#799](https://github.com/andymai/brepkit/issues/799)) ([6bd1ff6](https://github.com/andymai/brepkit/commit/6bd1ff6e1decc6b8125617a733440b17adef05ff))

## [2.103.0](https://github.com/andymai/brepkit/compare/v2.102.13...v2.103.0) (2026-06-14)


### Features

* **loft:** preserve curved corners for two-profile lofts ([#797](https://github.com/andymai/brepkit/issues/797)) ([29ea1b3](https://github.com/andymai/brepkit/commit/29ea1b307963e5df98942733129b3cec2d8388ae))

## [2.102.13](https://github.com/andymai/brepkit/compare/v2.102.12...v2.102.13) (2026-06-13)


### Bug Fixes

* **boolean:** restrict analytic FF curves + merge coincident junction edges ([#795](https://github.com/andymai/brepkit/issues/795)) ([b52fa56](https://github.com/andymai/brepkit/commit/b52fa56140ab2c18f675e64cf2c43b82ade09102))

## [2.102.12](https://github.com/andymai/brepkit/compare/v2.102.11...v2.102.12) (2026-06-13)


### Bug Fixes

* **algo:** resolve d4 shelled-box + lip fuse (holed-face & section-arrangement splitting) ([#792](https://github.com/andymai/brepkit/issues/792)) ([3535f0b](https://github.com/andymai/brepkit/commit/3535f0bfdbfc9b899776b6ae90e553f4b73646ca))

## [2.102.11](https://github.com/andymai/brepkit/compare/v2.102.10...v2.102.11) (2026-06-13)


### Bug Fixes

* **algo:** keep coincident same-domain cap faces in fuse/intersect ([#790](https://github.com/andymai/brepkit/issues/790)) ([89f218c](https://github.com/andymai/brepkit/commit/89f218c65a4b5a9fccbef3a0ef23c4adccb66706))

## [2.102.10](https://github.com/andymai/brepkit/compare/v2.102.9...v2.102.10) (2026-06-10)


### Bug Fixes

* **algo:** correct sequential multi-tool cuts on thin-walled solids ([#779](https://github.com/andymai/brepkit/issues/779)) ([45e8fb4](https://github.com/andymai/brepkit/commit/45e8fb4c71e5f66d8867e83d63832792cc885a8e))

## [2.102.9](https://github.com/andymai/brepkit/compare/v2.102.8...v2.102.9) (2026-06-10)


### Bug Fixes

* **algo:** post-merge review follow-ups for rounded-rect booleans ([#783](https://github.com/andymai/brepkit/issues/783)) ([e433a81](https://github.com/andymai/brepkit/commit/e433a8150c58f3a923d77cc4021391f740628494))
* **operations:** build shell arc edges along wire traversal direction ([#781](https://github.com/andymai/brepkit/issues/781)) ([f771eb9](https://github.com/andymai/brepkit/commit/f771eb90c0039d2b56bae17785834f396660b406))
* **tessellate:** route grouped solid tessellation through the watertight shared-edge pipeline ([#780](https://github.com/andymai/brepkit/issues/780)) ([ba4f07b](https://github.com/andymai/brepkit/commit/ba4f07bcc60d49ab59b126c724c60771507ab5ea))

## [2.102.8](https://github.com/andymai/brepkit/compare/v2.102.7...v2.102.8) (2026-06-10)


### Bug Fixes

* **algo:** valid GFA booleans for rounded-rect prisms at coplanar interfaces ([#778](https://github.com/andymai/brepkit/issues/778)) ([c31888d](https://github.com/andymai/brepkit/commit/c31888d1624eb07532e2a89f623045756ea3e2b4))

## [2.102.7](https://github.com/andymai/brepkit/compare/v2.102.6...v2.102.7) (2026-06-10)


### Bug Fixes

* **algo:** total-order float comparison in collinear cut sort ([#776](https://github.com/andymai/brepkit/issues/776)) ([21fd3cd](https://github.com/andymai/brepkit/commit/21fd3cd9ee4b90e3b78e655def8866ece46cdedd))

## [2.102.6](https://github.com/andymai/brepkit/compare/v2.102.5...v2.102.6) (2026-06-10)


### Bug Fixes

* **algo:** deterministic iteration in GFA pipeline ([#774](https://github.com/andymai/brepkit/issues/774)) ([4b84679](https://github.com/andymai/brepkit/commit/4b84679aa1b80054b7c294b4429d7234de10a477))

## [2.102.5](https://github.com/andymai/brepkit/compare/v2.102.4...v2.102.5) (2026-06-10)


### Bug Fixes

* **algo:** require mutual containment for boundary-tolerant same-domain merge ([#772](https://github.com/andymai/brepkit/issues/772)) ([31de678](https://github.com/andymai/brepkit/commit/31de6785562201675cfaa52947939734b5270e8c))

## [2.102.4](https://github.com/andymai/brepkit/compare/v2.102.3...v2.102.4) (2026-06-10)


### Bug Fixes

* **algo:** drop hole-nested section edges; fix(operations): genus-aware boolean acceptance ([#768](https://github.com/andymai/brepkit/issues/768)) ([3abebe1](https://github.com/andymai/brepkit/commit/3abebe16f12644d768ffb50a68d5530c5caa7cc1))
* **algo:** trim coincident closed-circle sections per face ([#767](https://github.com/andymai/brepkit/issues/767)) ([213330b](https://github.com/andymai/brepkit/commit/213330bfc789ec2541afcbf5356b417f249bbf49))

## [2.102.3](https://github.com/andymai/brepkit/compare/v2.102.2...v2.102.3) (2026-06-10)


### Bug Fixes

* **algo:** filter section curves to mutual face footprints; fix(operations): loft cap winding ([#766](https://github.com/andymai/brepkit/issues/766)) ([90d48be](https://github.com/andymai/brepkit/commit/90d48bef877cef2397ba6a8077c13a4121d21aca))

## [2.102.2](https://github.com/andymai/brepkit/compare/v2.102.1...v2.102.2) (2026-06-10)


### Bug Fixes

* **algo:** contain edge-face crossings to face boundaries; orient inner wires by face reversal ([#761](https://github.com/andymai/brepkit/issues/761)) ([63b914d](https://github.com/andymai/brepkit/commit/63b914d5b1a5fe85ff220ab16b2ce1302c20ea57))

## [2.102.1](https://github.com/andymai/brepkit/compare/v2.102.0...v2.102.1) (2026-06-10)


### Bug Fixes

* **algo:** assemble disjoint result pieces into outer shell; fix(operations): hole-aware strict boolean acceptance gate ([#762](https://github.com/andymai/brepkit/issues/762)) ([213f355](https://github.com/andymai/brepkit/commit/213f355adfe16abbd937c9bfb47dab966969401c))
* **algo:** propagate split-edge images to unsplit neighbor faces ([#760](https://github.com/andymai/brepkit/issues/760)) ([822213e](https://github.com/andymai/brepkit/commit/822213e141886cb4a458d3d417ae33b52784f69b))
* **operations:** deterministic hashing in mesh tessellation path ([#764](https://github.com/andymai/brepkit/issues/764)) ([410d491](https://github.com/andymai/brepkit/commit/410d491d5337aa7e79b26e9cfe305bdfa1b92409))
* **tessellate:** deterministic vertex welding; fix(algo): honor face reversal in same-domain orientation ([#759](https://github.com/andymai/brepkit/issues/759)) ([2ff70e6](https://github.com/andymai/brepkit/commit/2ff70e6a0e69148ace2ec7dcd2e20c61f76eebe6))

## [2.102.0](https://github.com/andymai/brepkit/compare/v2.101.3...v2.102.0) (2026-06-09)


### Features

* **algo:** split u-periodic faces into bands at internal section circles ([#756](https://github.com/andymai/brepkit/issues/756)) ([39e9425](https://github.com/andymai/brepkit/commit/39e9425fd9e21a95c5aa9db48440389f28481d4e))


### Bug Fixes

* **algo:** adopt existing boundary vertices as seams for closed section curves ([#755](https://github.com/andymai/brepkit/issues/755)) ([3342271](https://github.com/andymai/brepkit/commit/3342271cdc0ec9f63e3b752c9dd699fe0aecad1c))
* **algo:** trim plane-plane section curves to mutual face overlap ([#754](https://github.com/andymai/brepkit/issues/754)) ([e692c9c](https://github.com/andymai/brepkit/commit/e692c9cb3fd50960a44c6876a345d1d2424cdc5b))

## [2.101.3](https://github.com/andymai/brepkit/compare/v2.101.2...v2.101.3) (2026-06-03)


### Bug Fixes

* **heal:** deterministic same-domain merge ordering ([#748](https://github.com/andymai/brepkit/issues/748)) ([d51ca74](https://github.com/andymai/brepkit/commit/d51ca74a441a74c52f9081b4ea4b648763c7192a))

## [2.101.2](https://github.com/andymai/brepkit/compare/v2.101.1...v2.101.2) (2026-05-29)


### Bug Fixes

* **offset:** make planar wire/polygon offset sign winding-robust ([#741](https://github.com/andymai/brepkit/issues/741)) ([fcabaeb](https://github.com/andymai/brepkit/commit/fcabaeb20034ac5b9501a1aaa78c39a462b8612d))

## [2.101.1](https://github.com/andymai/brepkit/compare/v2.101.0...v2.101.1) (2026-05-29)


### Bug Fixes

* **fillet:** variable fillet removes material instead of inflating volume ([#739](https://github.com/andymai/brepkit/issues/739)) ([7398d23](https://github.com/andymai/brepkit/commit/7398d23c19516aade199f64fecf9de8ae163e977))

## [2.101.0](https://github.com/andymai/brepkit/compare/v2.100.0...v2.101.0) (2026-05-29)


### Features

* **wasm:** route wire offsets through join-aware builder (offsetWire2DWithJoin) ([#737](https://github.com/andymai/brepkit/issues/737)) ([cd41676](https://github.com/andymai/brepkit/commit/cd416764fd52a1388568eb819ed325e817937ee6))

## [2.100.0](https://github.com/andymai/brepkit/compare/v2.99.0...v2.100.0) (2026-05-29)


### Features

* **wasm:** add copyFace binding for face deep-copy ([#736](https://github.com/andymai/brepkit/issues/736)) ([c766b9c](https://github.com/andymai/brepkit/commit/c766b9c27ff2bd4d86b43055d027664344f94419))


### Bug Fixes

* **fillet:** correct corner over-removal in all-edges rolling-ball fillet ([#734](https://github.com/andymai/brepkit/issues/734)) ([d0ce22c](https://github.com/andymai/brepkit/commit/d0ce22cd7e69022e8f976c676b3dcf48f8e88812))

## [2.99.0](https://github.com/andymai/brepkit/compare/v2.98.0...v2.99.0) (2026-05-29)


### Features

* **heal:** merge co-surface face groups with holes in unify_same_domain ([#731](https://github.com/andymai/brepkit/issues/731)) ([c4c03ca](https://github.com/andymai/brepkit/commit/c4c03ca8aec4aafcd9f488ef54d71dc14d867e5d))

## [2.98.0](https://github.com/andymai/brepkit/compare/v2.97.2...v2.98.0) (2026-05-29)


### Features

* **wasm:** expose type-gated free-form surface data extraction ([#729](https://github.com/andymai/brepkit/issues/729)) ([b9c01f7](https://github.com/andymai/brepkit/commit/b9c01f71eda5cbcbdd3d8f404a7185a86d8c73a0))

## [2.97.2](https://github.com/andymai/brepkit/compare/v2.97.1...v2.97.2) (2026-05-29)


### Bug Fixes

* **topology:** orient planar face normal by wire winding ([#726](https://github.com/andymai/brepkit/issues/726)) ([fe59a48](https://github.com/andymai/brepkit/commit/fe59a488d519292464fb4cc7dccd55d8b866cbe2))

## [2.97.1](https://github.com/andymai/brepkit/compare/v2.97.0...v2.97.1) (2026-05-29)


### Bug Fixes

* **tessellate:** use max curvature radius for ellipse facet density ([#724](https://github.com/andymai/brepkit/issues/724)) ([b4faef5](https://github.com/andymai/brepkit/commit/b4faef5d8fbf276fce92af714843d5f7330db9be))

## [2.97.0](https://github.com/andymai/brepkit/compare/v2.96.0...v2.97.0) (2026-05-29)


### Features

* **topology:** validate wire planarity before planar face construction ([#722](https://github.com/andymai/brepkit/issues/722)) ([8e8ca24](https://github.com/andymai/brepkit/commit/8e8ca246fcc8812093c97ab9e60ea50bd3f828d5))

## [2.96.0](https://github.com/andymai/brepkit/compare/v2.95.0...v2.96.0) (2026-05-29)


### Features

* **loft:** exact analytic skinning across coaxial circle stacks ([#720](https://github.com/andymai/brepkit/issues/720)) ([0794754](https://github.com/andymai/brepkit/commit/07947544ca6ff31205bbb48c218febef02017799))

## [2.95.0](https://github.com/andymai/brepkit/compare/v2.94.0...v2.95.0) (2026-05-29)


### Features

* **boolean:** empty result for disjoint intersect and section miss ([#718](https://github.com/andymai/brepkit/issues/718)) ([7ec776c](https://github.com/andymai/brepkit/commit/7ec776cc91db4d2a10847cb8880b7f4dfc504287))

## [2.94.0](https://github.com/andymai/brepkit/compare/v2.93.0...v2.94.0) (2026-05-29)


### Features

* **tessellate:** add angular tolerance for curvature-driven arc density ([#717](https://github.com/andymai/brepkit/issues/717)) ([a9403e5](https://github.com/andymai/brepkit/commit/a9403e52a1801ef306d009d967b9001cdd64c05d))
* **wasm:** expose read-only NURBS curve/surface data extraction ([#715](https://github.com/andymai/brepkit/issues/715)) ([64266b4](https://github.com/andymai/brepkit/commit/64266b4a0193f75b0903f6af9477d0cda6b7fdc6))

## [2.93.0](https://github.com/andymai/brepkit/compare/v2.92.0...v2.93.0) (2026-05-20)


### Features

* **heal:** split self-intersecting inner wires ([#696](https://github.com/andymai/brepkit/issues/696) follow-up) ([#710](https://github.com/andymai/brepkit/issues/710)) ([3758a16](https://github.com/andymai/brepkit/commit/3758a167fb0b5e746a40630c01f72b57b71b6c31))

## [2.92.0](https://github.com/andymai/brepkit/compare/v2.91.2...v2.92.0) (2026-05-20)


### Features

* **heal:** cross-face collinear-vertex collapse pass ([#696](https://github.com/andymai/brepkit/issues/696) follow-up) ([#708](https://github.com/andymai/brepkit/issues/708)) ([948ffc6](https://github.com/andymai/brepkit/commit/948ffc6d2b80bc846c985a78dc65e49788404211))

## [2.91.2](https://github.com/andymai/brepkit/compare/v2.91.1...v2.91.2) (2026-05-20)


### Bug Fixes

* **operations:** planarity-aware tessellation-artifact dedup in mesh_boolean ([#696](https://github.com/andymai/brepkit/issues/696)) ([#706](https://github.com/andymai/brepkit/issues/706)) ([42e6a3a](https://github.com/andymai/brepkit/commit/42e6a3a30ff6468471163f6bb695bbb002f20edf))

## [2.91.1](https://github.com/andymai/brepkit/compare/v2.91.0...v2.91.1) (2026-05-20)


### Bug Fixes

* **algo:** preserve dropped holes in face splitter ([#696](https://github.com/andymai/brepkit/issues/696) diagnostic) ([#703](https://github.com/andymai/brepkit/issues/703)) ([9fca2e2](https://github.com/andymai/brepkit/commit/9fca2e2141d4935c900b04cc66c5abbfc2d20585))

## [2.91.0](https://github.com/andymai/brepkit/compare/v2.90.2...v2.91.0) (2026-05-20)


### Features

* **wasm:** bridge Rust log calls to JS console ([#696](https://github.com/andymai/brepkit/issues/696) diagnostics) ([#701](https://github.com/andymai/brepkit/issues/701)) ([a2e7733](https://github.com/andymai/brepkit/commit/a2e773303473d0b72838c439190c6986a1a609c7))

## [2.90.2](https://github.com/andymai/brepkit/compare/v2.90.1...v2.90.2) (2026-05-20)


### Bug Fixes

* **algo:** within-rank same-domain detection with point-in-face containment ([#696](https://github.com/andymai/brepkit/issues/696)) ([#699](https://github.com/andymai/brepkit/issues/699)) ([dd4b53a](https://github.com/andymai/brepkit/commit/dd4b53a3fba2989ba716d45b3a9edaaeeb490e5a))

## [2.90.1](https://github.com/andymai/brepkit/compare/v2.90.0...v2.90.1) (2026-05-20)


### Bug Fixes

* **tessellate:** partial fix for [#696](https://github.com/andymai/brepkit/issues/696) — dedupe coincident triangles + NM diagnostics ([#697](https://github.com/andymai/brepkit/issues/697)) ([923d04d](https://github.com/andymai/brepkit/commit/923d04d7daaa4516edb08e5ea359e2285751b264))

## [2.90.0](https://github.com/andymai/brepkit/compare/v2.89.2...v2.90.0) (2026-05-20)


### Features

* **boolean:** box-sphere intersect analytic shortcut (closes box-sphere perf gap) ([#694](https://github.com/andymai/brepkit/issues/694)) ([113df1b](https://github.com/andymai/brepkit/commit/113df1b8eec027b2c36c3d4140563fa00786dec8))

## [2.89.2](https://github.com/andymai/brepkit/compare/v2.89.1...v2.89.2) (2026-05-20)


### Bug Fixes

* **algo:** close compound boolean variance + lay foundation for box-sphere intersect ([#692](https://github.com/andymai/brepkit/issues/692)) ([b8cf167](https://github.com/andymai/brepkit/commit/b8cf167da4f4dd06babfb33c6ce142cd6121754f))

## [2.89.1](https://github.com/andymai/brepkit/compare/v2.89.0...v2.89.1) (2026-05-20)


### Bug Fixes

* **algo:** two HashMap iteration sites driving 64-cut bench variance ([#689](https://github.com/andymai/brepkit/issues/689)) ([fa2fdb7](https://github.com/andymai/brepkit/commit/fa2fdb7c5106f6d9eec21ee92b214fe074b48e83))

## [2.89.0](https://github.com/andymai/brepkit/compare/v2.88.1...v2.89.0) (2026-05-19)


### Features

* **topology+wasm:** add makeCircleEdgeWithRef / makeEllipseEdgeWithRef bindings ([#684](https://github.com/andymai/brepkit/issues/684)) ([72ab8ab](https://github.com/andymai/brepkit/commit/72ab8abece4dda4d98f347f2cc99e150efd7fbf1))

## [2.88.1](https://github.com/andymai/brepkit/compare/v2.88.0...v2.88.1) (2026-05-19)


### Bug Fixes

* **boolean:** correct intersect/cut for containment + classify empty results clearly ([#681](https://github.com/andymai/brepkit/issues/681)) ([ef7a777](https://github.com/andymai/brepkit/commit/ef7a777ded3ae4022b1ec26f051c93beb75f2e7c))
* **boolean:** deterministic face order in face_components ([#683](https://github.com/andymai/brepkit/issues/683)) ([5a200f6](https://github.com/andymai/brepkit/commit/5a200f640569bc448625b9c779b2314615921bc4))

## [2.88.0](https://github.com/andymai/brepkit/compare/v2.87.1...v2.88.0) (2026-05-19)


### Features

* **topology+wasm:** add makeCircleEdge / makeEllipseEdge bindings ([#679](https://github.com/andymai/brepkit/issues/679)) ([40f8de8](https://github.com/andymai/brepkit/commit/40f8de803c90675f1dc5081018b4b5558153b0b6))

## [2.87.1](https://github.com/andymai/brepkit/compare/v2.87.0...v2.87.1) (2026-05-18)


### Bug Fixes

* **boolean:** restore all-3-dims aabb_strictly_contains ([#675](https://github.com/andymai/brepkit/issues/675)) ([fe792a0](https://github.com/andymai/brepkit/commit/fe792a0666f6ba91c42fa4e14175024d29348edc))

## [2.87.0](https://github.com/andymai/brepkit/compare/v2.86.1...v2.87.0) (2026-05-18)


### Features

* **parity:** land 7 cleanroom-target fixes against brepjs spec ([#673](https://github.com/andymai/brepkit/issues/673)) ([cf15d9b](https://github.com/andymai/brepkit/commit/cf15d9bf77a9643d535170bc147406a1c5cc5ee8))

## [2.86.1](https://github.com/andymai/brepkit/compare/v2.86.0...v2.86.1) (2026-05-09)


### Bug Fixes

* **io:** mesh writers (OBJ/PLY/glTF) walk inner (cavity) shells ([#666](https://github.com/andymai/brepkit/issues/666)) ([3735254](https://github.com/andymai/brepkit/commit/3735254fb280e525c05c9ed173232c63bdbb5430))

## [2.86.0](https://github.com/andymai/brepkit/compare/v2.85.5...v2.86.0) (2026-05-09)


### Features

* **wasm:** register convertToElementary in batch dispatch ([#654](https://github.com/andymai/brepkit/issues/654)) ([d4b8b10](https://github.com/andymai/brepkit/commit/d4b8b1022055c60c2a0577ef6c478def1e2018e6))

## [2.85.5](https://github.com/andymai/brepkit/compare/v2.85.4...v2.85.5) (2026-05-09)


### Bug Fixes

* **heal:** fix_split_common_vertex walks inner (cavity) shells ([#663](https://github.com/andymai/brepkit/issues/663)) ([64ef366](https://github.com/andymai/brepkit/commit/64ef3661ff6b75062361b4619338c918f2310309))

## [2.85.4](https://github.com/andymai/brepkit/compare/v2.85.3...v2.85.4) (2026-05-09)


### Bug Fixes

* **heal:** remove_internal_wires walks inner (cavity) shells ([#661](https://github.com/andymai/brepkit/issues/661)) ([712a988](https://github.com/andymai/brepkit/commit/712a9887c89ab25367ef701bbf38cd7d3de49955))

## [2.85.3](https://github.com/andymai/brepkit/compare/v2.85.2...v2.85.3) (2026-05-08)


### Bug Fixes

* **heal:** analyze_contents counts inner (cavity) shell entities ([#659](https://github.com/andymai/brepkit/issues/659)) ([e0a8ac0](https://github.com/andymai/brepkit/commit/e0a8ac0ed4fc321d015469ebb7094aab6bca0840))
* **heal:** check_bspline_restrictions walks inner (cavity) shells ([#658](https://github.com/andymai/brepkit/issues/658)) ([5910daa](https://github.com/andymai/brepkit/commit/5910daa967f7389fbaccf785426f03e8c4fb0dc8))

## [2.85.2](https://github.com/andymai/brepkit/compare/v2.85.1...v2.85.2) (2026-05-08)


### Bug Fixes

* **heal:** fix_small_faces walks inner (cavity) shells ([#656](https://github.com/andymai/brepkit/issues/656)) ([84407b5](https://github.com/andymai/brepkit/commit/84407b571cf75645fb6855efeafbc9d18b4fc390))

## [2.85.1](https://github.com/andymai/brepkit/compare/v2.85.0...v2.85.1) (2026-05-08)


### Bug Fixes

* **heal:** convert_to_elementary now walks inner (cavity) shells ([#652](https://github.com/andymai/brepkit/issues/652)) ([0b8247b](https://github.com/andymai/brepkit/commit/0b8247bc2f8fa5ba4edcdab9e3b31065c2f3f85f))

## [2.85.0](https://github.com/andymai/brepkit/compare/v2.84.0...v2.85.0) (2026-05-08)


### Features

* **wasm:** expose convertToElementary binding ([#648](https://github.com/andymai/brepkit/issues/648)) ([ef6bca2](https://github.com/andymai/brepkit/commit/ef6bca2b32807766f84e00bdd9f990a55b117f91))

## [2.84.0](https://github.com/andymai/brepkit/compare/v2.83.0...v2.84.0) (2026-05-08)


### Features

* **heal:** convert_to_elementary pipeline op now also converts edges ([#645](https://github.com/andymai/brepkit/issues/645)) ([2edb879](https://github.com/andymai/brepkit/commit/2edb879d4dc862cfc59a616061d0faffa5382cd8))

## [2.83.0](https://github.com/andymai/brepkit/compare/v2.82.0...v2.83.0) (2026-05-08)


### Features

* **heal:** convert NURBS edges to analytic curves via recognize_curve ([#636](https://github.com/andymai/brepkit/issues/636)) ([1934f74](https://github.com/andymai/brepkit/commit/1934f7470ac299267e8cba91afa3cc8178e2a565))

## [2.82.0](https://github.com/andymai/brepkit/compare/v2.81.0...v2.82.0) (2026-05-08)


### Features

* **geometry:** recognize NURBS surfaces as cones ([#640](https://github.com/andymai/brepkit/issues/640)) ([b37d547](https://github.com/andymai/brepkit/commit/b37d547f390fedcd4af8a6ac1b04332ce5992db0))
* **geometry:** recognize NURBS surfaces as toruses ([#635](https://github.com/andymai/brepkit/issues/635)) ([e438d2a](https://github.com/andymai/brepkit/commit/e438d2acb3a9074fca911a6d536a90de56169f21))


### Bug Fixes

* **geometry:** clean up parabola recognition (PR [#638](https://github.com/andymai/brepkit/issues/638) review) ([#642](https://github.com/andymai/brepkit/issues/642)) ([628141e](https://github.com/andymai/brepkit/commit/628141ea62bd1634cef3f904f5e890e7dc162abc))

## [2.81.0](https://github.com/andymai/brepkit/compare/v2.80.0...v2.81.0) (2026-05-08)


### Features

* **geometry:** recognize NURBS curves as parabolas ([#638](https://github.com/andymai/brepkit/issues/638)) ([d8c71d3](https://github.com/andymai/brepkit/commit/d8c71d39742b6049ee3cc2e6740964be56c29697))

## [2.80.0](https://github.com/andymai/brepkit/compare/v2.79.0...v2.80.0) (2026-05-08)


### Features

* **geometry:** recognize NURBS curves as hyperbolas ([#632](https://github.com/andymai/brepkit/issues/632)) ([67fc81a](https://github.com/andymai/brepkit/commit/67fc81a94da17f0fb98935c7fe604dc249d688f6))

## [2.79.0](https://github.com/andymai/brepkit/compare/v2.78.0...v2.79.0) (2026-05-08)


### Features

* **geometry:** recognize NURBS curves as ellipses ([#630](https://github.com/andymai/brepkit/issues/630)) ([2dc7529](https://github.com/andymai/brepkit/commit/2dc7529fbf735f9e4906516529c87bed7264fdc5))

## [2.78.0](https://github.com/andymai/brepkit/compare/v2.77.0...v2.78.0) (2026-05-08)


### Features

* **heal:** exact rational ellipse_to_nurbs ([#623](https://github.com/andymai/brepkit/issues/623)) ([b326527](https://github.com/andymai/brepkit/commit/b3265275254cee8f6e07574f03550097485869c5))

## [2.77.0](https://github.com/andymai/brepkit/compare/v2.76.0...v2.77.0) (2026-05-08)


### Features

* **heal:** exact rational hyperbola_to_nurbs ([#627](https://github.com/andymai/brepkit/issues/627)) ([5c2bd7f](https://github.com/andymai/brepkit/commit/5c2bd7fe0949f36dcb182a231475f6ba699003ca))

## [2.76.0](https://github.com/andymai/brepkit/compare/v2.75.0...v2.76.0) (2026-05-08)


### Features

* **heal:** exact parabola_to_nurbs (degree-2 Bézier) ([#625](https://github.com/andymai/brepkit/issues/625)) ([09aa16c](https://github.com/andymai/brepkit/commit/09aa16cc4754614e806b730adcd9491a2a893499))

## [2.75.0](https://github.com/andymai/brepkit/compare/v2.74.0...v2.75.0) (2026-05-08)


### Features

* **heal:** exact rational NURBS for sphere ([#620](https://github.com/andymai/brepkit/issues/620)) ([40bae59](https://github.com/andymai/brepkit/commit/40bae5942dca848048dd3a29db96a99d9149d6ef))
* **heal:** exact rational NURBS for torus — surface→NURBS matrix complete ([#622](https://github.com/andymai/brepkit/issues/622)) ([83c0fb4](https://github.com/andymai/brepkit/commit/83c0fb45b1c6afb8f86f662b9d61500180b6e953))

## [2.74.0](https://github.com/andymai/brepkit/compare/v2.73.0...v2.74.0) (2026-05-08)


### Features

* **heal:** widened-tolerance 3D gap closing in fix_gaps_3d ([#616](https://github.com/andymai/brepkit/issues/616)) ([4f602bd](https://github.com/andymai/brepkit/commit/4f602bd6e1a7d85872f7e4a0cfc3347c9fd86cfa))

## [2.73.0](https://github.com/andymai/brepkit/compare/v2.72.0...v2.73.0) (2026-05-08)


### Features

* **heal:** wire SameParameter into per-face fix pipeline ([#614](https://github.com/andymai/brepkit/issues/614)) ([9dd97d9](https://github.com/andymai/brepkit/commit/9dd97d9af0e7d73d370d4ca3919cb769c1df6733))

## [2.72.0](https://github.com/andymai/brepkit/compare/v2.71.0...v2.72.0) (2026-05-08)


### Features

* **heal:** implement split_surface_at_u/v for NURBS sub-patch extraction ([#612](https://github.com/andymai/brepkit/issues/612)) ([1f797f3](https://github.com/andymai/brepkit/commit/1f797f33febe284d1b904cf736211022e661e2d4))

## [2.71.0](https://github.com/andymai/brepkit/compare/v2.70.0...v2.71.0) (2026-05-08)


### Features

* **heal:** exact rational NURBS for cone, thin-wrap cylinder/sphere/torus ([#610](https://github.com/andymai/brepkit/issues/610)) ([0410935](https://github.com/andymai/brepkit/commit/0410935be86e9dd6caf00eee276c8a9ce9a1b462))

## [2.70.0](https://github.com/andymai/brepkit/compare/v2.69.0...v2.70.0) (2026-05-08)


### Features

* **blend:** cone-cone coaxial analytic chamfer (shared axis → cone) ([#598](https://github.com/andymai/brepkit/issues/598)) ([cc5054b](https://github.com/andymai/brepkit/commit/cc5054b8afe9d7907b640ac9f439f5546c43d245))

## [2.69.0](https://github.com/andymai/brepkit/compare/v2.68.0...v2.69.0) (2026-05-08)


### Features

* **blend:** cylinder-cylinder analytic chamfer (parallel axes → plane) ([#596](https://github.com/andymai/brepkit/issues/596)) ([2938f65](https://github.com/andymai/brepkit/commit/2938f65d3f90d1fa242f861ee003eba1feb43b26))

## [2.68.0](https://github.com/andymai/brepkit/compare/v2.67.0...v2.68.0) (2026-05-08)


### Features

* **blend:** cone-cone coaxial analytic fillet (shared axis → torus) ([#594](https://github.com/andymai/brepkit/issues/594)) ([9516a69](https://github.com/andymai/brepkit/commit/9516a694becb6419cd4cd823763fbbe33e6b0637))

## [2.67.0](https://github.com/andymai/brepkit/compare/v2.66.0...v2.67.0) (2026-05-08)


### Features

* **blend:** concave + mixed sphere-cone analytic chamfer (4-way matrix) ([#590](https://github.com/andymai/brepkit/issues/590)) ([eb423fa](https://github.com/andymai/brepkit/commit/eb423fad4dfa12275bdca70a054e8a5707a590d9))
* **blend:** cylinder-cylinder analytic fillet (parallel axes → cylinder) ([#592](https://github.com/andymai/brepkit/issues/592)) ([d85a88b](https://github.com/andymai/brepkit/commit/d85a88b06c16b2b36fed6025017b3d97fc93d2c1))

## [2.66.0](https://github.com/andymai/brepkit/compare/v2.65.0...v2.66.0) (2026-05-08)


### Features

* **blend:** concave + mixed sphere-cone analytic fillet (4-way matrix) ([#588](https://github.com/andymai/brepkit/issues/588)) ([fe66857](https://github.com/andymai/brepkit/commit/fe66857783a98805b0f8082948e39c5ff2820cca))

## [2.65.0](https://github.com/andymai/brepkit/compare/v2.64.0...v2.65.0) (2026-05-08)


### Features

* **blend:** concave + mixed sphere-cylinder analytic chamfer (4-way matrix) ([#585](https://github.com/andymai/brepkit/issues/585)) ([29f433a](https://github.com/andymai/brepkit/commit/29f433a2742f0da69c9655d8e585ffdd0f12565a))

## [2.64.0](https://github.com/andymai/brepkit/compare/v2.63.0...v2.64.0) (2026-05-08)


### Features

* **blend:** convex sphere-cone analytic chamfer (axisymmetric corner → cone) ([#583](https://github.com/andymai/brepkit/issues/583)) ([d665913](https://github.com/andymai/brepkit/commit/d66591389430c7a5819f05e6ff973ef366087e7e))

## [2.63.0](https://github.com/andymai/brepkit/compare/v2.62.0...v2.63.0) (2026-05-08)


### Features

* **blend:** convex sphere-cone analytic fillet (axisymmetric corner → torus) ([#581](https://github.com/andymai/brepkit/issues/581)) ([3543697](https://github.com/andymai/brepkit/commit/35436978211cdb2f6849f2e919c7842f51e0c223))

## [2.62.0](https://github.com/andymai/brepkit/compare/v2.61.0...v2.62.0) (2026-05-08)


### Features

* **blend:** convex sphere-cylinder analytic chamfer (axisymmetric corner → cone) ([#580](https://github.com/andymai/brepkit/issues/580)) ([44d4304](https://github.com/andymai/brepkit/commit/44d4304902dba9dc2a14ad41e2c42b07518cbd29))
* **blend:** sphere-cylinder analytic fillet (axisymmetric corner → torus) ([#578](https://github.com/andymai/brepkit/issues/578)) ([adf6d12](https://github.com/andymai/brepkit/commit/adf6d1282124ce046f1d8af5653c2498b4b4161b))

## [2.61.0](https://github.com/andymai/brepkit/compare/v2.60.0...v2.61.0) (2026-05-08)


### Features

* **blend:** convex sphere-sphere analytic chamfer (two intersecting spheres → cone) ([#576](https://github.com/andymai/brepkit/issues/576)) ([9437765](https://github.com/andymai/brepkit/commit/94377659a12ec33a6270083b1957e44408fbdb47))

## [2.60.0](https://github.com/andymai/brepkit/compare/v2.59.0...v2.60.0) (2026-05-08)


### Features

* **blend:** concave + mixed sphere-sphere analytic fillet (4-way matrix) ([#574](https://github.com/andymai/brepkit/issues/574)) ([b683dd4](https://github.com/andymai/brepkit/commit/b683dd40dd11a29f6a1cd34250bcfac3c95b2f64))

## [2.59.0](https://github.com/andymai/brepkit/compare/v2.58.0...v2.59.0) (2026-05-08)


### Features

* **blend:** concave plane-sphere analytic chamfer (pocket / hole rim → cone) ([#572](https://github.com/andymai/brepkit/issues/572)) ([f2da56c](https://github.com/andymai/brepkit/commit/f2da56cb4bd5def574eb97eda4c79ef1f10cd35a))
* **blend:** convex plane-sphere analytic chamfer (sphere on plate → cone) ([#570](https://github.com/andymai/brepkit/issues/570)) ([deb0b07](https://github.com/andymai/brepkit/commit/deb0b075168738179744fc87bf23dc87ac1106c8))
* **blend:** convex sphere-sphere analytic fillet (two intersecting spheres → torus) ([#573](https://github.com/andymai/brepkit/issues/573)) ([c9e1a6c](https://github.com/andymai/brepkit/commit/c9e1a6c64b75df27263fd90836020dd7a285e238))

## [2.58.0](https://github.com/andymai/brepkit/compare/v2.57.0...v2.58.0) (2026-05-08)


### Features

* **blend:** concave plane-sphere analytic fillet (pocket / hole rim → torus) ([#568](https://github.com/andymai/brepkit/issues/568)) ([2494d21](https://github.com/andymai/brepkit/commit/2494d217d2ee9934d3d2b55c814793b675c837b0))

## [2.57.0](https://github.com/andymai/brepkit/compare/v2.56.0...v2.57.0) (2026-05-08)


### Features

* **blend:** convex plane-sphere analytic fillet (sphere on plate → torus) ([#566](https://github.com/andymai/brepkit/issues/566)) ([d8637e7](https://github.com/andymai/brepkit/commit/d8637e7e6d9531d971d0cf96e24ad8bd0ed6b806))

## [2.56.0](https://github.com/andymai/brepkit/compare/v2.55.0...v2.56.0) (2026-05-08)


### Features

* **blend:** concave plane-cone chamfer (top rim of tapered hole) ([#564](https://github.com/andymai/brepkit/issues/564)) ([d50958f](https://github.com/andymai/brepkit/commit/d50958f2cd670c769b33fe91b154738732314073))

## [2.55.0](https://github.com/andymai/brepkit/compare/v2.54.0...v2.55.0) (2026-05-08)


### Features

* **blend:** concave plane-cylinder chamfer (chamfer top rim of hole) ([#562](https://github.com/andymai/brepkit/issues/562)) ([89eeea9](https://github.com/andymai/brepkit/commit/89eeea9225d038d4539c7d763548702ce67cfc12))

## [2.54.0](https://github.com/andymai/brepkit/compare/v2.53.0...v2.54.0) (2026-05-08)


### Features

* **blend:** concave plane-cone fillet (tapered hole through plate) ([#560](https://github.com/andymai/brepkit/issues/560)) ([a5ded91](https://github.com/andymai/brepkit/commit/a5ded91018e04461631a87716da54b3db3b98244))

## [2.53.0](https://github.com/andymai/brepkit/compare/v2.52.0...v2.53.0) (2026-05-08)


### Features

* **blend:** concave plane-cylinder fillet (hole through plate) ([#558](https://github.com/andymai/brepkit/issues/558)) ([7b721c4](https://github.com/andymai/brepkit/commit/7b721c4292f7375d52b27700ed6989fe6829e448))

## [2.52.0](https://github.com/andymai/brepkit/compare/v2.51.0...v2.52.0) (2026-05-08)


### Features

* **operations:** coaxial-torus boolean shortcut ([#556](https://github.com/andymai/brepkit/issues/556)) ([4818907](https://github.com/andymai/brepkit/commit/4818907c1b70304ed9b9435fcce444dcdc5f46db))

## [2.51.0](https://github.com/andymai/brepkit/compare/v2.50.0...v2.51.0) (2026-05-08)


### Features

* **blend:** analytic plane-cone chamfer → exact cone surface ([#554](https://github.com/andymai/brepkit/issues/554)) ([6e5ddd1](https://github.com/andymai/brepkit/commit/6e5ddd139a7e49f1df4b722d13f949100b023723))

## [2.50.0](https://github.com/andymai/brepkit/compare/v2.49.0...v2.50.0) (2026-05-08)


### Features

* **blend:** analytic plane-cylinder chamfer → exact cone surface ([#552](https://github.com/andymai/brepkit/issues/552)) ([5b65ab2](https://github.com/andymai/brepkit/commit/5b65ab253219d588781cbf842e9cda5bee17c85d))

## [2.49.0](https://github.com/andymai/brepkit/compare/v2.48.0...v2.49.0) (2026-05-08)


### Features

* **blend:** analytic plane-cone fillet → exact torus surface ([#550](https://github.com/andymai/brepkit/issues/550)) ([8197f23](https://github.com/andymai/brepkit/commit/8197f23ef9d5e70db469eb1571b52fd8fac99783))

## [2.48.0](https://github.com/andymai/brepkit/compare/v2.47.0...v2.48.0) (2026-05-08)


### Features

* **blend:** analytic plane-cylinder fillet → exact torus surface ([#547](https://github.com/andymai/brepkit/issues/547)) ([8c71b84](https://github.com/andymai/brepkit/commit/8c71b8461b3d4ae7b9a59a9205a298b1e45b24ce))
* **operations:** concentric-sphere boolean shortcut ([#549](https://github.com/andymai/brepkit/issues/549)) ([fd4e7fe](https://github.com/andymai/brepkit/commit/fd4e7fe2275815a476a75f88e2b30074888a051e))

## [2.47.0](https://github.com/andymai/brepkit/compare/v2.46.0...v2.47.0) (2026-05-08)


### Features

* **heal:** merge co-circular and co-elliptical arcs in unify_same_domain ([#545](https://github.com/andymai/brepkit/issues/545)) ([d18ffbb](https://github.com/andymai/brepkit/commit/d18ffbbd6beb04361eae713e521597a48a74d2ff))

## [2.46.0](https://github.com/andymai/brepkit/compare/v2.45.0...v2.46.0) (2026-05-07)


### Features

* **heal:** wire up convert_to_bspline analytic→NURBS conversion ([#543](https://github.com/andymai/brepkit/issues/543)) ([420cb46](https://github.com/andymai/brepkit/commit/420cb468569292c52a878288e7574d0d93160bc3))

## [2.45.0](https://github.com/andymai/brepkit/compare/v2.44.1...v2.45.0) (2026-05-06)


### Features

* **operations:** analytic boolean prologue shortcuts for boxes / coaxial cylinders & cones ([#541](https://github.com/andymai/brepkit/issues/541)) ([2d8e08c](https://github.com/andymai/brepkit/commit/2d8e08ccb099a1566110bfef5c179e25ab68bd10))

## [2.44.1](https://github.com/andymai/brepkit/compare/v2.44.0...v2.44.1) (2026-04-30)


### Bug Fixes

* **algo:** preserve pave_block_id through disc-loop path; refine pinning test diagnosis ([#535](https://github.com/andymai/brepkit/issues/535)) ([2f81629](https://github.com/andymai/brepkit/commit/2f816298cb9fa067885b57e5ae777b1affb30881))

## [2.44.0](https://github.com/andymai/brepkit/compare/v2.43.10...v2.44.0) (2026-04-30)


### Features

* **algo:** coincident-face boolean corpus + Torus same-domain detection ([#531](https://github.com/andymai/brepkit/issues/531)) ([eeb275f](https://github.com/andymai/brepkit/commit/eeb275f4e92701afa3e6da52e0375b85396a9ef5))

## [2.43.10](https://github.com/andymai/brepkit/compare/v2.43.9...v2.43.10) (2026-04-13)


### Bug Fixes

* **ci:** add timeout to Test job to prevent 6-hour hangs ([#524](https://github.com/andymai/brepkit/issues/524)) ([ab1d64b](https://github.com/andymai/brepkit/commit/ab1d64b16ed1b6be873fc437cdacab0ee8ce23fa))

## [2.43.9](https://github.com/andymai/brepkit/compare/v2.43.8...v2.43.9) (2026-04-07)


### Bug Fixes

* **algo:** deterministic face rebuild order in merge_duplicate_edges ([#522](https://github.com/andymai/brepkit/issues/522)) ([7c46072](https://github.com/andymai/brepkit/commit/7c46072df546d62ad77de38e74ee7aa38b745d18))
* **blend:** respect face reversal for analytic fillet normals ([#490](https://github.com/andymai/brepkit/issues/490)) ([#515](https://github.com/andymai/brepkit/issues/515)) ([454a361](https://github.com/andymai/brepkit/commit/454a361356fdedd84481f20edeed99f5a7a34b43))

## [2.43.8](https://github.com/andymai/brepkit/compare/v2.43.7...v2.43.8) (2026-04-07)


### Bug Fixes

* **algo:** deterministic vertex creation in cross-rank shared pool ([#520](https://github.com/andymai/brepkit/issues/520)) ([ea22217](https://github.com/andymai/brepkit/commit/ea222175829f71f18be83adbd82088bfcfcc06d2))

## [2.43.7](https://github.com/andymai/brepkit/compare/v2.43.6...v2.43.7) (2026-04-07)


### Bug Fixes

* **measure:** use face vertices for cylinder AABB expansion ([#490](https://github.com/andymai/brepkit/issues/490)) ([#512](https://github.com/andymai/brepkit/issues/512)) ([e16ec33](https://github.com/andymai/brepkit/commit/e16ec3304080d8757ab8b492319a51352bd3bc16))

## [2.43.6](https://github.com/andymai/brepkit/compare/v2.43.5...v2.43.6) (2026-03-30)


### Bug Fixes

* **blend:** use contact NURBS curves for blend face edges ([#509](https://github.com/andymai/brepkit/issues/509)) ([8d5238d](https://github.com/andymai/brepkit/commit/8d5238d02b75387eb99f427a47fca70d76e24e68))

## [2.43.5](https://github.com/andymai/brepkit/compare/v2.43.4...v2.43.5) (2026-03-30)


### Bug Fixes

* **blend:** rework vertex blend corner patches for correct multi-edge fillet volume ([#490](https://github.com/andymai/brepkit/issues/490)) ([#507](https://github.com/andymai/brepkit/issues/507)) ([e5979e6](https://github.com/andymai/brepkit/commit/e5979e67c2e5ffcf3afa6f10bb9b28559773a8a6))

## [2.43.4](https://github.com/andymai/brepkit/compare/v2.43.3...v2.43.4) (2026-03-29)


### Bug Fixes

* **algo:** correctness and robustness improvements from architecture review ([#503](https://github.com/andymai/brepkit/issues/503)) ([3017358](https://github.com/andymai/brepkit/commit/3017358b12db7789a51fecf55e9b749d85da1935))

## [2.43.3](https://github.com/andymai/brepkit/compare/v2.43.2...v2.43.3) (2026-03-29)


### Bug Fixes

* **wasm:** toBREP returns STEP format ([#497](https://github.com/andymai/brepkit/issues/497)) ([#501](https://github.com/andymai/brepkit/issues/501)) ([2f2f63d](https://github.com/andymai/brepkit/commit/2f2f63dee23b4fe2939ab27a090c5469953c17cf))

## [2.43.2](https://github.com/andymai/brepkit/compare/v2.43.1...v2.43.2) (2026-03-28)


### Bug Fixes

* address 7 open issues ([#491](https://github.com/andymai/brepkit/issues/491)-[#498](https://github.com/andymai/brepkit/issues/498)) ([#499](https://github.com/andymai/brepkit/issues/499)) ([e446ad7](https://github.com/andymai/brepkit/commit/e446ad787f29102ca61760f38aef4bdc928a5874))

## [2.43.1](https://github.com/andymai/brepkit/compare/v2.43.0...v2.43.1) (2026-03-28)


### Bug Fixes

* **algo:** closed-curve handling and disc classification ([#488](https://github.com/andymai/brepkit/issues/488)) ([3b3c1fd](https://github.com/andymai/brepkit/commit/3b3c1fdb857b75f5945d3ab4712d10358e44a982))

## [2.43.0](https://github.com/andymai/brepkit/compare/v2.42.0...v2.43.0) (2026-03-27)


### Features

* **algo:** curve-level section edges for non-Line FF intersections ([#487](https://github.com/andymai/brepkit/issues/487)) ([4476ccc](https://github.com/andymai/brepkit/commit/4476cccb9e35b3d5c0874c12b40ed8fd989dc53e))


### Bug Fixes

* **algo:** address PR [#484](https://github.com/andymai/brepkit/issues/484) review + add IN edge collection ([#485](https://github.com/andymai/brepkit/issues/485)) ([2cb0a9a](https://github.com/andymai/brepkit/commit/2cb0a9a58a7295a4a78c50993d7eec6e52c2a9fd))

## [2.42.0](https://github.com/andymai/brepkit/compare/v2.41.10...v2.42.0) (2026-03-27)


### Features

* **algo:** add GfaShapeStore — isolated topology for GFA pipeline ([#482](https://github.com/andymai/brepkit/issues/482)) ([2cca40e](https://github.com/andymai/brepkit/commit/2cca40ef62e9440de28b17bb04ba57c1272228af))
* **algo:** create CommonBlocks for coplanar touching boundary edges ([#484](https://github.com/andymai/brepkit/issues/484)) ([a289a11](https://github.com/andymai/brepkit/commit/a289a11f10c3f1fe08c1a052e52c76039a7a378e))

## [2.41.10](https://github.com/andymai/brepkit/compare/v2.41.9...v2.41.10) (2026-03-27)


### Bug Fixes

* **ops:** merge duplicate vertices in GFA result + relax face counts ([#480](https://github.com/andymai/brepkit/issues/480)) ([8e05e39](https://github.com/andymai/brepkit/commit/8e05e3981c5536911a53fe373f0ade0b25c55ebd))

## [2.41.9](https://github.com/andymai/brepkit/compare/v2.41.8...v2.41.9) (2026-03-27)


### Bug Fixes

* **algo:** add FF curve boundary filter via Cyrus-Beck clipping ([#477](https://github.com/andymai/brepkit/issues/477)) ([ffcdba4](https://github.com/andymai/brepkit/commit/ffcdba42cf890303e25b0ae28fc87203acac0fb6))

## [2.41.8](https://github.com/andymai/brepkit/compare/v2.41.7...v2.41.8) (2026-03-27)


### Bug Fixes

* **algo:** Line-only forward=true + un-ignore 9 tests (47→38) ([#475](https://github.com/andymai/brepkit/issues/475)) ([1baaccb](https://github.com/andymai/brepkit/commit/1baaccb79cf07467afaf49197195788e0afbcb48))

## [2.41.7](https://github.com/andymai/brepkit/compare/v2.41.6...v2.41.7) (2026-03-27)


### Bug Fixes

* **algo:** fix forward flag for new edges — un-ignore 5 tests (47→42) ([#473](https://github.com/andymai/brepkit/issues/473)) ([35e7aa0](https://github.com/andymai/brepkit/commit/35e7aa0db52f69a6db27aabcabf4e23a0ac9d979))

## [2.41.6](https://github.com/andymai/brepkit/compare/v2.41.5...v2.41.6) (2026-03-27)


### Bug Fixes

* **algo:** remove section edge sharing between sub-faces ([#471](https://github.com/andymai/brepkit/issues/471)) ([63e8b8c](https://github.com/andymai/brepkit/commit/63e8b8c5d0d5979e2b9a36ba46e8681305e9686d))

## [2.41.5](https://github.com/andymai/brepkit/compare/v2.41.4...v2.41.5) (2026-03-27)


### Bug Fixes

* **algo:** remove boundary edge cache to prevent VertexId mismatches ([#469](https://github.com/andymai/brepkit/issues/469)) ([ae44244](https://github.com/andymai/brepkit/commit/ae4424492ca8ed325302c499729715398a48cf50))

## [2.41.4](https://github.com/andymai/brepkit/compare/v2.41.3...v2.41.4) (2026-03-27)


### Bug Fixes

* **algo:** cross-rank shared vertex pool for Euler correctness ([#466](https://github.com/andymai/brepkit/issues/466)) ([243e98e](https://github.com/andymai/brepkit/commit/243e98e3a4364760c795b36dfda8459c14a54025))

## [2.41.3](https://github.com/andymai/brepkit/compare/v2.41.2...v2.41.3) (2026-03-26)


### Bug Fixes

* **algo:** SD selection for Cut + boundary edge sharing ([#464](https://github.com/andymai/brepkit/issues/464)) ([e713885](https://github.com/andymai/brepkit/commit/e713885769368627791670acef6168cc2518300d))

## [2.41.2](https://github.com/andymai/brepkit/compare/v2.41.1...v2.41.2) (2026-03-26)


### Bug Fixes

* **algo:** SD selection for Cut + 7 tests un-ignored (62→55) ([#462](https://github.com/andymai/brepkit/issues/462)) ([e66a8f2](https://github.com/andymai/brepkit/commit/e66a8f21d6f0bbae0a5213b41b0ba95cbb446ecc))

## [2.41.1](https://github.com/andymai/brepkit/compare/v2.41.0...v2.41.1) (2026-03-26)


### Bug Fixes

* **ops:** correct volume for GFA boolean results — un-ignores fuse_overlapping_cubes ([#459](https://github.com/andymai/brepkit/issues/459)) ([d1544a5](https://github.com/andymai/brepkit/commit/d1544a561de8262bb000af2e4e34f95291c288b6))

## [2.41.0](https://github.com/andymai/brepkit/compare/v2.40.0...v2.41.0) (2026-03-26)


### Features

* **algo:** per-rank SubFace vertex merge — manifold topology achieved ([#456](https://github.com/andymai/brepkit/issues/456)) ([06ea83e](https://github.com/andymai/brepkit/commit/06ea83effe89a31f8e006671dc04b097bc1e1eac))

## [2.40.0](https://github.com/andymai/brepkit/compare/v2.39.1...v2.40.0) (2026-03-26)


### Features

* **algo:** rebuild_face_with_fresh_vertices (disabled, V=16 infrastructure) ([#453](https://github.com/andymai/brepkit/issues/453)) ([963e22d](https://github.com/andymai/brepkit/commit/963e22dd907a7927afa537a55ea8db3aff108518))

## [2.39.1](https://github.com/andymai/brepkit/compare/v2.39.0...v2.39.1) (2026-03-26)


### Bug Fixes

* **algo,ops:** restore PB cache fix + Euler gate (missed in [#450](https://github.com/andymai/brepkit/issues/450) squash) ([#451](https://github.com/andymai/brepkit/issues/451)) ([9af6524](https://github.com/andymai/brepkit/commit/9af6524c72ea27960db4bd56cf967861949aba85))

## [2.39.0](https://github.com/andymai/brepkit/compare/v2.38.0...v2.39.0) (2026-03-26)


### Features

* **algo:** fresh-vertex CB pre-pass for cross-face sharing ([#448](https://github.com/andymai/brepkit/issues/448)) ([c006c64](https://github.com/andymai/brepkit/commit/c006c64cc71a3529dd9931b77114f6082f546f93))
* **algo:** per-rank fresh-vertex pools + CB pre-pass for vertex sharing ([#450](https://github.com/andymai/brepkit/issues/450)) ([f112638](https://github.com/andymai/brepkit/commit/f112638756e92ee71d86e18375f7ed6642642541))

## [2.38.0](https://github.com/andymai/brepkit/compare/v2.37.7...v2.38.0) (2026-03-25)


### Features

* **algo:** PB vertex registry + per-face vertex seeding ([#446](https://github.com/andymai/brepkit/issues/446)) ([e35fdb7](https://github.com/andymai/brepkit/commit/e35fdb7396932d64743487a780d3dffe29b5cca9))

## [2.37.7](https://github.com/andymai/brepkit/compare/v2.37.6...v2.37.7) (2026-03-25)


### Bug Fixes

* **ops:** miter sweep edge sharing + test paths + quantization scale ([#444](https://github.com/andymai/brepkit/issues/444)) ([2b0d9a2](https://github.com/andymai/brepkit/commit/2b0d9a25b471cd52e7f06c26593d6b3142a6f4b2))

## [2.37.6](https://github.com/andymai/brepkit/compare/v2.37.5...v2.37.6) (2026-03-25)


### Bug Fixes

* **algo:** reduce VERTEX_DEDUP_SCALE from 1e12 to 1e10 ([#441](https://github.com/andymai/brepkit/issues/441)) ([cd57af8](https://github.com/andymai/brepkit/commit/cd57af846282f83bc815a7e787bd5a960e529212))

## [2.37.5](https://github.com/andymai/brepkit/compare/v2.37.4...v2.37.5) (2026-03-25)


### Bug Fixes

* **ops:** position-based vertex matching in find_shared_vertex ([#439](https://github.com/andymai/brepkit/issues/439)) ([c52bc7e](https://github.com/andymai/brepkit/commit/c52bc7e497d5ff4485f5f58f457fc2aa5d00efd7))

## [2.37.4](https://github.com/andymai/brepkit/compare/v2.37.3...v2.37.4) (2026-03-25)


### Bug Fixes

* **ops:** position-based edge adjacency in unify_faces ([#437](https://github.com/andymai/brepkit/issues/437)) ([abc4e4c](https://github.com/andymai/brepkit/commit/abc4e4c6f4c669e2e9f2cccb160ed809faa3b3de))

## [2.37.3](https://github.com/andymai/brepkit/compare/v2.37.2...v2.37.3) (2026-03-25)


### Bug Fixes

* **algo:** deduplicate coplanar FF section edges — 0 non-manifold ([#435](https://github.com/andymai/brepkit/issues/435)) ([cd5fc0a](https://github.com/andymai/brepkit/commit/cd5fc0a86e63db6d045397b7381789f603a4bb50))

## [2.37.2](https://github.com/andymai/brepkit/compare/v2.37.1...v2.37.2) (2026-03-25)


### Bug Fixes

* **algo:** BTreeMap in GFA arena — deterministic boolean pipeline ([#433](https://github.com/andymai/brepkit/issues/433)) ([5c41f8a](https://github.com/andymai/brepkit/commit/5c41f8ae98e13353b59459570a96f354e25eae4d))

## [2.37.1](https://github.com/andymai/brepkit/compare/v2.37.0...v2.37.1) (2026-03-25)


### Bug Fixes

* **algo:** deterministic face processing + GFA manifold verification ([#432](https://github.com/andymai/brepkit/issues/432)) ([de35405](https://github.com/andymai/brepkit/commit/de35405ceb7d40d4093bfd8b6e461501997fad50))
* **algo:** revert SD replacement + verify GFA manifoldness ([#431](https://github.com/andymai/brepkit/issues/431)) ([92e862b](https://github.com/andymai/brepkit/commit/92e862b9f2bb3fb0bd8525afde74c2bed10c1230))
* **algo:** SD face replacement + interior point PlaneFrame fix ([#429](https://github.com/andymai/brepkit/issues/429)) ([99d1080](https://github.com/andymai/brepkit/commit/99d10808783f742230fefe361a9f041e233d05cc))

## [2.37.0](https://github.com/andymai/brepkit/compare/v2.36.3...v2.37.0) (2026-03-25)


### Features

* **algo:** GFA parity foundations — link_existing + CB edge fixes ([#426](https://github.com/andymai/brepkit/issues/426)) ([17a2d28](https://github.com/andymai/brepkit/commit/17a2d28707a2140e68f9300a46a0a4cfc67b5a05))

## [2.36.3](https://github.com/andymai/brepkit/compare/v2.36.2...v2.36.3) (2026-03-24)


### Bug Fixes

* **ops:** address PR [#421](https://github.com/andymai/brepkit/issues/421) review — fix swapped AABB guards, deduplicate logic ([#423](https://github.com/andymai/brepkit/issues/423)) ([ef42dc0](https://github.com/andymai/brepkit/commit/ef42dc06ec77c4224d12451a5b278755fb7edf65))

## [2.36.2](https://github.com/andymai/brepkit/compare/v2.36.1...v2.36.2) (2026-03-24)


### Bug Fixes

* **ops:** AABB containment fallback for tessellated solid booleans ([#421](https://github.com/andymai/brepkit/issues/421)) ([1cbca93](https://github.com/andymai/brepkit/commit/1cbca93785ee718a0269c2910df951786a55090d))

## [2.36.1](https://github.com/andymai/brepkit/compare/v2.36.0...v2.36.1) (2026-03-24)


### Bug Fixes

* **algo:** tighten vertex dedup scale to 1e12 in face splitter ([#419](https://github.com/andymai/brepkit/issues/419)) ([e134d77](https://github.com/andymai/brepkit/commit/e134d77f893d0d286f17850e8d59469479073639))

## [2.36.0](https://github.com/andymai/brepkit/compare/v2.35.0...v2.36.0) (2026-03-24)


### Features

* **algo:** use split-edge vertices for CB section edges in face splitter ([#418](https://github.com/andymai/brepkit/issues/418)) ([0eb57ec](https://github.com/andymai/brepkit/commit/0eb57ec8929040a80cd0f90fcfa1e35499d9b0f1))
* **algo:** VV vertex canonicalization in unsplit face rebuild ([#415](https://github.com/andymai/brepkit/issues/415)) ([cacd715](https://github.com/andymai/brepkit/commit/cacd715cac85cef2edac18605a62ee71654163d7))

## [2.35.0](https://github.com/andymai/brepkit/compare/v2.34.0...v2.35.0) (2026-03-24)


### Features

* **algo:** edge-set hashing for same-domain face detection ([#414](https://github.com/andymai/brepkit/issues/414)) ([548f366](https://github.com/andymai/brepkit/commit/548f366b3ee0c3b01484a0de6fc5c58ec1dc5e7b))
* **algo:** rebuild unsplit faces with CommonBlock shared edges ([#412](https://github.com/andymai/brepkit/issues/412)) ([3afe48a](https://github.com/andymai/brepkit/commit/3afe48a89b960b20b7971547b38548d5e1562b81))

## [2.34.0](https://github.com/andymai/brepkit/compare/v2.33.0...v2.34.0) (2026-03-24)


### Features

* **algo:** fix cylinder-box boolean — single-edge internal loops ([#409](https://github.com/andymai/brepkit/issues/409)) ([dec13a1](https://github.com/andymai/brepkit/commit/dec13a17b26114f71a8f131ccb10ed2509137047))
* **algo:** SD face handling refactor — identity+orientation model ([#407](https://github.com/andymai/brepkit/issues/407)) ([dcf8d1f](https://github.com/andymai/brepkit/commit/dcf8d1fc4140ba5037c1220eefac12431e68eaa6))

## [2.33.0](https://github.com/andymai/brepkit/compare/v2.32.0...v2.33.0) (2026-03-23)


### Features

* **algo:** add Phase FF-coplanar for coplanar face section edges ([#405](https://github.com/andymai/brepkit/issues/405)) ([4e2826b](https://github.com/andymai/brepkit/commit/4e2826bf3ccaf43ce4a14351ff10e1e63bc93d48))

## [2.32.0](https://github.com/andymai/brepkit/compare/v2.31.0...v2.32.0) (2026-03-23)


### Features

* **sketch:** add arc entity, 9 constraints, tangent support, WASM bindings ([#403](https://github.com/andymai/brepkit/issues/403)) ([4bc2909](https://github.com/andymai/brepkit/commit/4bc2909e39506e1b7c5088dfbb93965607de428a))

## [2.31.0](https://github.com/andymai/brepkit/compare/v2.30.0...v2.31.0) (2026-03-23)


### Features

* **algo:** position-based VPair connectivity + orientation-aware edge merge ([#400](https://github.com/andymai/brepkit/issues/400)) ([ff6f1b6](https://github.com/andymai/brepkit/commit/ff6f1b611d927bff81ece8af29f43c89b646cd01))
* **algo:** seed face vertex cache from VV-merged vertices ([#397](https://github.com/andymai/brepkit/issues/397)) ([714bc3b](https://github.com/andymai/brepkit/commit/714bc3b338eef22408f1bab4b564c6b63437cdf4))
* **operations:** fix unify_faces vertex identity mismatch + un-ignore 10 tests ([#401](https://github.com/andymai/brepkit/issues/401)) ([52c8b77](https://github.com/andymai/brepkit/commit/52c8b7708ae88ee66e5c38c0f12baa2e0a693fd7))

## [2.30.0](https://github.com/andymai/brepkit/compare/v2.29.1...v2.30.0) (2026-03-23)


### Features

* **algo:** CB position-based edge sharing in face splitter ([#394](https://github.com/andymai/brepkit/issues/394)) ([107d891](https://github.com/andymai/brepkit/commit/107d8917afbaf06d52989c9d62c1ffe82e6c6dcd))

## [2.29.1](https://github.com/andymai/brepkit/compare/v2.29.0...v2.29.1) (2026-03-22)


### Bug Fixes

* **algo:** discard boundary-coincident section edges in face splitter ([#392](https://github.com/andymai/brepkit/issues/392)) ([a86ec22](https://github.com/andymai/brepkit/commit/a86ec2228ff2c2781fddc174082a8bfc2e305821))

## [2.29.0](https://github.com/andymai/brepkit/compare/v2.28.0...v2.29.0) (2026-03-22)


### Features

* **algo:** post-BOP edge merge + un-ignore 7 passing tests ([#389](https://github.com/andymai/brepkit/issues/389)) ([0716fac](https://github.com/andymai/brepkit/commit/0716facc843036a4ba9abfaebb845139237a814d))

## [2.28.0](https://github.com/andymai/brepkit/compare/v2.27.0...v2.28.0) (2026-03-22)


### Features

* **algo:** BuilderSolid + CommonBlock — OCCT-style shell assembly ([#387](https://github.com/andymai/brepkit/issues/387)) ([ef5c985](https://github.com/andymai/brepkit/commit/ef5c985ec526049175fd7ed1c757cdcea4050d59))

## [2.27.0](https://github.com/andymai/brepkit/compare/v2.26.0...v2.27.0) (2026-03-22)


### Features

* **algo:** GFA hardening phase 2 — edge sharing + shell sewing ([#385](https://github.com/andymai/brepkit/issues/385)) ([a614c01](https://github.com/andymai/brepkit/commit/a614c016d2d20d33cbb858a23e3871a72772ef11))


### Bug Fixes

* **boolean:** handle identical-solid cut in containment shortcut ([40ce3a6](https://github.com/andymai/brepkit/commit/40ce3a6469771f68df36344037780b915d166636))

## [2.26.0](https://github.com/andymai/brepkit/compare/v2.25.0...v2.26.0) (2026-03-22)


### Features

* **algo:** GFA pipeline hardening — FaceClass::On, BOP fixes, fast paths ([#383](https://github.com/andymai/brepkit/issues/383)) ([eae4969](https://github.com/andymai/brepkit/commit/eae496936cd4e21bb741159f28a6779c4179e432))

## [2.25.0](https://github.com/andymai/brepkit/compare/v2.24.0...v2.25.0) (2026-03-21)


### Features

* **offset:** cylinder and sphere offset support ([#379](https://github.com/andymai/brepkit/issues/379)) ([488eb80](https://github.com/andymai/brepkit/commit/488eb804bf58d29179b3188dfa8187d62952341f))

## [2.24.0](https://github.com/andymai/brepkit/compare/v2.23.0...v2.24.0) (2026-03-20)


### Features

* **offset:** add brepkit-offset crate — solid offset engine ([#333](https://github.com/andymai/brepkit/issues/333)) ([780435c](https://github.com/andymai/brepkit/commit/780435c2b84825909c4c16152855f5bde85d6bb9))

## [2.23.0](https://github.com/andymai/brepkit/compare/v2.22.0...v2.23.0) (2026-03-20)


### Features

* **geometry:** add brepkit-geometry crate — sampling, extrema, conversion ([#329](https://github.com/andymai/brepkit/issues/329)) ([056ab0c](https://github.com/andymai/brepkit/commit/056ab0c44a2866807b8430390d2ab04860bafa58))

## [2.22.0](https://github.com/andymai/brepkit/compare/v2.21.0...v2.22.0) (2026-03-20)


### Features

* **check:** add brepkit-check crate — topology algorithms for classification, validation, properties, distance ([#327](https://github.com/andymai/brepkit/issues/327)) ([#327](https://github.com/andymai/brepkit/issues/327)) ([405c41b](https://github.com/andymai/brepkit/commit/405c41b93703b8c520304fcb51fc9447e62f2221))
* **heal:** add brepkit-heal crate for comprehensive shape healing ([#326](https://github.com/andymai/brepkit/issues/326)) ([ab91cc7](https://github.com/andymai/brepkit/commit/ab91cc7e42c98211552dbbf08c17cdd0f2746a26))

## [2.21.0](https://github.com/andymai/brepkit/compare/v2.20.0...v2.21.0) (2026-03-20)


### Features

* **blend:** OCCT-style walking-based fillet/chamfer engine ([#324](https://github.com/andymai/brepkit/issues/324)) ([d0e3491](https://github.com/andymai/brepkit/commit/d0e3491e06207cc8d1c0fbe0353098b61370b4c0))

## [2.20.0](https://github.com/andymai/brepkit/compare/v2.19.0...v2.20.0) (2026-03-19)


### Features

* **ops:** add BooleanState for deterministic face provenance ([#322](https://github.com/andymai/brepkit/issues/322)) ([3523312](https://github.com/andymai/brepkit/commit/35233125eec8f6ef15f7ae12975126e29d79c26b))


### Bug Fixes

* **ops:** outer-wire-only edges in BuilderSolid ([#320](https://github.com/andymai/brepkit/issues/320)) ([93e6188](https://github.com/andymai/brepkit/commit/93e618829886e88ab3f74d17128c221a3adce9d5))

## [2.19.0](https://github.com/andymai/brepkit/compare/v2.18.3...v2.19.0) (2026-03-19)


### Features

* **ops:** pcurve registration + pcurve_binormal for BuilderSolid ([#318](https://github.com/andymai/brepkit/issues/318)) ([6a6ca15](https://github.com/andymai/brepkit/commit/6a6ca150bcc9ba636c097491e5390dc15512d891))


### Bug Fixes

* **ops:** add BuilderSolid scaffold + surface normal fix ([#317](https://github.com/andymai/brepkit/issues/317)) ([b862d9b](https://github.com/andymai/brepkit/commit/b862d9b897051d9f7fb69f563511e0df38134286))

## [2.18.3](https://github.com/andymai/brepkit/compare/v2.18.2...v2.18.3) (2026-03-19)


### Bug Fixes

* **ops:** add normal pre-check to unify_faces ([#314](https://github.com/andymai/brepkit/issues/314)) ([0cc477c](https://github.com/andymai/brepkit/commit/0cc477c2dcecf402cc4e5ee21a135cc93594f87d))
* **ops:** remove both_complex guard from boolean dispatch ([#315](https://github.com/andymai/brepkit/issues/315)) ([a9d821f](https://github.com/andymai/brepkit/commit/a9d821fc2e97897399c11e1eb372a79509b8dbb7))

## [2.18.2](https://github.com/andymai/brepkit/compare/v2.18.1...v2.18.2) (2026-03-19)


### Bug Fixes

* **algo:** GFA same-domain + crossing section edge bugs ([#311](https://github.com/andymai/brepkit/issues/311)) ([d62a310](https://github.com/andymai/brepkit/commit/d62a310e30761f5eac20f49ee1eff9863fca2e09))
* **ops:** D4 fuse — relax both_complex, skip nm_count/enforce_manifold ([#312](https://github.com/andymai/brepkit/issues/312)) ([50fda22](https://github.com/andymai/brepkit/commit/50fda22d9dc0a05bea8fe784da8ee361e1b5fdd2))

## [2.18.1](https://github.com/andymai/brepkit/compare/v2.18.0...v2.18.1) (2026-03-19)


### Bug Fixes

* **algo:** address PR review — Line-only clipping, scaled tolerance, test fixes ([df23983](https://github.com/andymai/brepkit/commit/df23983e9d9febbd9e2fb70bba23fb411b707933))
* **algo:** clip section edges to face boundary in GFA builder ([671d0ab](https://github.com/andymai/brepkit/commit/671d0ab6ee58a161fc9cb752890fc0d3add0aa34))
* **algo:** clip section edges to face boundary in GFA builder ([e2adcb1](https://github.com/andymai/brepkit/commit/e2adcb1e876ad759dc9ae8ae0d7d36ec9d4d1ec7))
* **algo:** validate GFA results before accepting — check manifold/Euler ([91e6cf4](https://github.com/andymai/brepkit/commit/91e6cf413d17656a2bf7ca85fbbed67dc6b61fb7))
* **algo:** validate GFA results with Euler check before accepting ([676d2c2](https://github.com/andymai/brepkit/commit/676d2c2578817302e06bc81cd42356317188d4fd))

## [2.18.0](https://github.com/andymai/brepkit/compare/v2.17.0...v2.18.0) (2026-03-19)


### Features

* **algo:** add post-processing to GFA results ([084a2d9](https://github.com/andymai/brepkit/commit/084a2d92d74e81c80583bbe794cc49de386265f6))
* **algo:** fix classification bugs, same-domain detection, enable GFA ([ebb8676](https://github.com/andymai/brepkit/commit/ebb8676e3db4b3addbe7ca3c3c5a158de2f17361))
* **algo:** handle ExactIntersectionCurve::Points via NURBS interpolation ([e20ce74](https://github.com/andymai/brepkit/commit/e20ce748530444169b6e03a162226471aafc5453))


### Bug Fixes

* **algo:** address PR review — AABB mid-samples, test strictness, early error ([2b2f0cf](https://github.com/andymai/brepkit/commit/2b2f0cf8fcc9ce45817c775f5cffb250f2a8b7cb))
* **algo:** address PR review — v-range sampling, tol threading, unify loop ([96b4322](https://github.com/andymai/brepkit/commit/96b432289c26b1d133c2fbf8638123d7f27e7024))
* **algo:** detect tangent edge-face contacts via golden section search ([290cdbc](https://github.com/andymai/brepkit/commit/290cdbc46351fa64654dfc5587e935dc7ab3c1d6))
* **algo:** pass face v-range hints to analytic-analytic intersection ([933f4be](https://github.com/andymai/brepkit/commit/933f4be1d594bdbacd83d51dc3b6139ede61418e))
* **algo:** trim FF plane-plane t_range to face AABB extents ([f8520e8](https://github.com/andymai/brepkit/commit/f8520e839500f58cb57c0ec99366174947ecd218))

## [2.17.0](https://github.com/andymai/brepkit/compare/v2.16.0...v2.17.0) (2026-03-19)


### Features

* **algo:** topology reconstruction + face count guard ([209df12](https://github.com/andymai/brepkit/commit/209df1260a4964c271a1fac76958a3efaf82d188))
* **algo:** topology reconstruction from SplitSubFace ([0db515d](https://github.com/andymai/brepkit/commit/0db515d2bbf1ef36d8b48f3bb6109ff22d9bb1be))
* **algo:** topology reconstruction, face count guard, performance timing ([24d5270](https://github.com/andymai/brepkit/commit/24d527009b0fbf81c97f310ac9f55ddb57843649))

## [2.16.0](https://github.com/andymai/brepkit/compare/v2.15.0...v2.16.0) (2026-03-19)


### Features

* **algo:** port full face splitting pipeline — wire builder, pcurve compute, face splitter ([df12aae](https://github.com/andymai/brepkit/commit/df12aae38d94ee87b99d2af12a851504d370ea54))
* **algo:** wire face splitter into GFA pipeline — per-sub-face interior points ([76fe30d](https://github.com/andymai/brepkit/commit/76fe30dfbb818a861f49f2755c10492833999cff))

## [2.15.0](https://github.com/andymai/brepkit/compare/v2.14.0...v2.15.0) (2026-03-19)


### Features

* **algo:** GFA boolean engine skeleton — brepkit-algo crate ([#301](https://github.com/andymai/brepkit/issues/301)) ([ca54aeb](https://github.com/andymai/brepkit/commit/ca54aebc5d68ccf54f5f0ce8d4db954302b8fec3))
* **algo:** phase 6+7 — classifiers, operations integration, cleanup ([#302](https://github.com/andymai/brepkit/issues/302)) ([38b8485](https://github.com/andymai/brepkit/commit/38b8485b826d28b8acb46b21f561814c6b2942c7))

## [2.14.0](https://github.com/andymai/brepkit/compare/v2.13.0...v2.14.0) (2026-03-18)


### Features

* **boolean_v2:** coplanar face handling — overlapping box support ([#298](https://github.com/andymai/brepkit/issues/298)) ([6c9f313](https://github.com/andymai/brepkit/commit/6c9f3135010958b2ab183444bba8b2f8bc1f7520))
* **boolean:** OCCT-style shell builder + analytic classification ([#299](https://github.com/andymai/brepkit/issues/299)) ([4680446](https://github.com/andymai/brepkit/commit/46804468f135e35e70e3024a0774c65c75828502))

## [2.13.0](https://github.com/andymai/brepkit/compare/v2.12.0...v2.13.0) (2026-03-17)


### Features

* **boolean_v2:** spec compliance — analytic-to-NURBS, preserve edges, generalize bypasses ([#296](https://github.com/andymai/brepkit/issues/296)) ([7f7e3ed](https://github.com/andymai/brepkit/commit/7f7e3ede486408a08bfa45403dc83c397f504525))
* **wasm:** add booleanV2 binding — switchover step 5 ([#295](https://github.com/andymai/brepkit/issues/295)) ([d964495](https://github.com/andymai/brepkit/commit/d964495d13eb4835406cd86f2d97f5be3f800c91))

## [2.12.0](https://github.com/andymai/brepkit/compare/v2.11.0...v2.12.0) (2026-03-17)


### Features

* **boolean_v2:** fix Steinmetz volume — step 3e complete ([#292](https://github.com/andymai/brepkit/issues/292)) ([c2df151](https://github.com/andymai/brepkit/commit/c2df1510fb3f063e7d8dae8a7e5f17275d08f143))
* **boolean_v2:** NURBS surface support — step 4 ([#293](https://github.com/andymai/brepkit/issues/293)) ([8e61b9b](https://github.com/andymai/brepkit/commit/8e61b9bf6f18dc91ff0715bcc6d4f23769b6a0a9))

## [2.11.0](https://github.com/andymai/brepkit/compare/v2.10.0...v2.11.0) (2026-03-17)


### Features

* **boolean_v2:** algebraic cylinder-cylinder intersection — step 3e ([#290](https://github.com/andymai/brepkit/issues/290)) ([c1a98a9](https://github.com/andymai/brepkit/commit/c1a98a94e3827d37a8789c9a9cf51e577af578ca))
* **boolean_v2:** fix sphere-cap and cone face-crossing tests — step 3d ([#289](https://github.com/andymai/brepkit/issues/289)) ([b8eac95](https://github.com/andymai/brepkit/commit/b8eac959375c03dc58c6fa856487e6c463b3eb2b))

## [2.10.0](https://github.com/andymai/brepkit/compare/v2.9.0...v2.10.0) (2026-03-17)


### Features

* **boolean_v2:** wire builder band formation — step 3c ([#287](https://github.com/andymai/brepkit/issues/287)) ([15777e1](https://github.com/andymai/brepkit/commit/15777e15fb1e90fb217e435cc20880ff402e20b3))

## [2.9.0](https://github.com/andymai/brepkit/compare/v2.8.0...v2.9.0) (2026-03-17)


### Features

* **boolean_v2:** face-crossing intersection infrastructure — step 3 ([#284](https://github.com/andymai/brepkit/issues/284)) ([cfbf788](https://github.com/andymai/brepkit/commit/cfbf7883555e481cb29666a59b51737343b37aa9))
* **boolean_v2:** seam-splitting for periodic surfaces — step 3b ([#285](https://github.com/andymai/brepkit/issues/285)) ([420f5da](https://github.com/andymai/brepkit/commit/420f5dafeaf22dd6047744ad3e203c5809f94ddd))

## [2.8.0](https://github.com/andymai/brepkit/compare/v2.7.0...v2.8.0) (2026-03-17)


### Features

* **boolean_v2:** all analytic surfaces — step 2 ([#282](https://github.com/andymai/brepkit/issues/282)) ([7e8edc7](https://github.com/andymai/brepkit/commit/7e8edc78f23aa46f6e116cd742c184bb10ebd75e))


### Bug Fixes

* **boolean_v2:** complete plane-only pipeline — 5 bugs, 8 new tests ([#281](https://github.com/andymai/brepkit/issues/281)) ([2a1a1d5](https://github.com/andymai/brepkit/commit/2a1a1d5f4a09d005fad6a20cf9ed6de9611f862e))

## [2.7.0](https://github.com/andymai/brepkit/compare/v2.6.3...v2.7.0) (2026-03-16)


### Features

* add Gauss quadrature, chord deviation to math; remove tessellation from classify + precompute ([38256d8](https://github.com/andymai/brepkit/commit/38256d810cd1fcdc87759cccd81c0c049f1c92be))
* **boolean_v2:** parameter-space boolean pipeline — step 1 (plane-only) ([#279](https://github.com/andymai/brepkit/issues/279)) ([ee63b09](https://github.com/andymai/brepkit/commit/ee63b094f8413269ef49d9cec3ea1970810fd5d6))


### Bug Fixes

* correct fillet contact direction and NURBS AABB computation ([9166cf4](https://github.com/andymai/brepkit/commit/9166cf480ec6b632e3dc51070316e996703621b9))
* force mesh boolean when torus faces present below threshold ([15ddff7](https://github.com/andymai/brepkit/commit/15ddff79bfe2575a6a19a4309166cd630ef791ae))
* inject coplanar polygon edges as chords for lofted boolean cuts ([17bff8a](https://github.com/andymai/brepkit/commit/17bff8af68599fadb5d8062797dd5eb3ca98fd0b))
* preserve inner wires through fillet + boolean surface preservation ([7080567](https://github.com/andymai/brepkit/commit/7080567b579da8736878c030a1b5dd2fb6a8dbcb))
* relax unify_faces plane tolerance and reduce torus tessellation ([95efb82](https://github.com/andymai/brepkit/commit/95efb8273443fe3e113afad1b72c500a610e2593))
* run unify_faces after fillet to minimize face count ([4bc8ee6](https://github.com/andymai/brepkit/commit/4bc8ee66a307228cbe1b1913f8c17371fe98aa46))
* stitch boundary edges from spatial-hash cell-boundary straddling ([70ff533](https://github.com/andymai/brepkit/commit/70ff533bf2ed55ee1a16a9f71fc92d0db7c00a0b))

## [2.6.3](https://github.com/andymai/brepkit/compare/v2.6.2...v2.6.3) (2026-03-16)


### Bug Fixes

* prevent boolean hang on complex solids from unify_faces ([#275](https://github.com/andymai/brepkit/issues/275)) ([4d7a372](https://github.com/andymai/brepkit/commit/4d7a3728045a94a5d5d8ec5517bfede53f6a2670))

## [2.6.2](https://github.com/andymai/brepkit/compare/v2.6.1...v2.6.2) (2026-03-15)


### Bug Fixes

* restore mesh boolean guard for high face-data entry counts ([#273](https://github.com/andymai/brepkit/issues/273)) ([6ee11f6](https://github.com/andymai/brepkit/commit/6ee11f65258a59c71cb4a9d7c765048dd1d8a9d0)), closes [#270](https://github.com/andymai/brepkit/issues/270)

## [2.6.1](https://github.com/andymai/brepkit/compare/v2.6.0...v2.6.1) (2026-03-15)


### Bug Fixes

* boolean face explosion regression ([#270](https://github.com/andymai/brepkit/issues/270)) ([#271](https://github.com/andymai/brepkit/issues/271)) ([270bf28](https://github.com/andymai/brepkit/commit/270bf280d43080520cd97005c992402422d0259c))
* cfg-gate rayon par_iter for wasm32 targets ([#261](https://github.com/andymai/brepkit/issues/261)) ([620b8d0](https://github.com/andymai/brepkit/commit/620b8d0198b13f31248800f8b2ab0b38d5fde3be)), closes [#258](https://github.com/andymai/brepkit/issues/258)

## [2.6.0](https://github.com/andymai/brepkit/compare/v2.5.3...v2.6.0) (2026-03-15)


### Features

* add solidEdges batch op, fix vacuous fillet tests ([#268](https://github.com/andymai/brepkit/issues/268)) ([53b46be](https://github.com/andymai/brepkit/commit/53b46be0cce1cae6dd14b7530e53cb50f141bedb))


### Bug Fixes

* address PR [#263](https://github.com/andymai/brepkit/issues/263) review comments ([#266](https://github.com/andymai/brepkit/issues/266)) ([24e1773](https://github.com/andymai/brepkit/commit/24e17731c5f4bb44feb98623ab6cce8add680349))

## [2.5.3](https://github.com/andymai/brepkit/compare/v2.5.2...v2.5.3) (2026-03-15)


### Bug Fixes

* skip unify_faces post-pass when all tools are disjoint ([447b21f](https://github.com/andymai/brepkit/commit/447b21fb2d04975f7c4f9dedef30257a7304966b))

## [2.5.2](https://github.com/andymai/brepkit/compare/v2.5.1...v2.5.2) (2026-03-15)


### Bug Fixes

* enable unify_faces for intermediate compound booleans ([#263](https://github.com/andymai/brepkit/issues/263)) ([5e2d175](https://github.com/andymai/brepkit/commit/5e2d1752a7dfd0ca02745398ac6ac3b919a831cd)), closes [#260](https://github.com/andymai/brepkit/issues/260)
* scale normal deviation to world-space sag in tessellation ([#262](https://github.com/andymai/brepkit/issues/262)) ([21a5e27](https://github.com/andymai/brepkit/commit/21a5e277eb63cc674bba17ee5e0ed75ef21116b0)), closes [#259](https://github.com/andymai/brepkit/issues/259)

## [2.5.1](https://github.com/andymai/brepkit/compare/v2.5.0...v2.5.1) (2026-03-15)


### Performance

* **boolean:** reuse BVH query buffers in classification ([#255](https://github.com/andymai/brepkit/issues/255)) ([1c93ecc](https://github.com/andymai/brepkit/commit/1c93eccf9d083b51506dad5b2b9528fd9663a2f3))
* **math:** OBB secondary filter for boolean intersection ([#254](https://github.com/andymai/brepkit/issues/254)) ([83f1372](https://github.com/andymai/brepkit/commit/83f13728388050fc5dd64f533c548bb567b4621b))
* **topology:** arena pre-allocation for boolean assembly ([#253](https://github.com/andymai/brepkit/issues/253)) ([94fac29](https://github.com/andymai/brepkit/commit/94fac296c3a98a5b0712b11ca9a11357ea0a28d4))
* **wasm:** copy-on-write checkpoints via Rc&lt;Topology&gt; ([#256](https://github.com/andymai/brepkit/issues/256)) ([9e9051c](https://github.com/andymai/brepkit/commit/9e9051c4d2617628e87d9c2960d33cbb38f7e1a2))

## [2.5.0](https://github.com/andymai/brepkit/compare/v2.4.1...v2.5.0) (2026-03-15)


### Features

* brepjs parity — 11 upstream fixes ([#250](https://github.com/andymai/brepkit/issues/250)) ([b72866c](https://github.com/andymai/brepkit/commit/b72866ceb7440b8477602fc7ca2a9b0a39ad7e28))


### Performance

* **nurbs:** buffer-reuse + power-basis Horner evaluation ([#8](https://github.com/andymai/brepkit/issues/8)) ([#251](https://github.com/andymai/brepkit/issues/251)) ([62e7013](https://github.com/andymai/brepkit/commit/62e70134adafbf6a15fbba5e1b05ce57f56dec76))

## [2.4.1](https://github.com/andymai/brepkit/compare/v2.4.0...v2.4.1) (2026-03-15)


### Performance

* **tessellate:** use Hilbert-ordered CDT point insertion ([#247](https://github.com/andymai/brepkit/issues/247)) ([172afdb](https://github.com/andymai/brepkit/commit/172afdb3b25594e2cf2002723924d93c76065c78))
* **topology:** use SmallVec for adjacency lists ([#248](https://github.com/andymai/brepkit/issues/248)) ([915cfc5](https://github.com/andymai/brepkit/commit/915cfc5be710466f8bf6308d5c65fee2e9592e87))

## [2.4.0](https://github.com/andymai/brepkit/compare/v2.3.2...v2.4.0) (2026-03-15)


### Features

* **fillet:** curved face overlap detection + fillet-on-fillet ([#38](https://github.com/andymai/brepkit/issues/38), [#39](https://github.com/andymai/brepkit/issues/39)) ([#230](https://github.com/andymai/brepkit/issues/230)) ([02e752b](https://github.com/andymai/brepkit/commit/02e752b8e8c114cbea8f9842ee3dd5580118fe60))


### Bug Fixes

* **tessellate:** tighter capacity bound for planar CDT output ([#241](https://github.com/andymai/brepkit/issues/241)) ([775a6d2](https://github.com/andymai/brepkit/commit/775a6d2cd2915503d6886448d841a9c3f71a6add))

## [2.3.2](https://github.com/andymai/brepkit/compare/v2.3.1...v2.3.2) (2026-03-15)


### Performance

* **math:** stack-allocate basis temporaries, add uniform find_span (perf [#7](https://github.com/andymai/brepkit/issues/7)) ([#239](https://github.com/andymai/brepkit/issues/239)) ([44963e2](https://github.com/andymai/brepkit/commit/44963e22df8724fcefdabdee1c1a54f163f4a094))
* **tessellate:** pre-allocate output vectors (perf [#5](https://github.com/andymai/brepkit/issues/5)) ([#238](https://github.com/andymai/brepkit/issues/238)) ([b81b373](https://github.com/andymai/brepkit/commit/b81b37370fb57565e5bfef15577e9729f86fe3bd))
* **wasm:** enable simd128 by default (perf [#2](https://github.com/andymai/brepkit/issues/2)) ([#235](https://github.com/andymai/brepkit/issues/235)) ([1b22d97](https://github.com/andymai/brepkit/commit/1b22d972d36c5c3497d9d4ffb56fb0670ba01c8c))

## [2.3.1](https://github.com/andymai/brepkit/compare/v2.3.0...v2.3.1) (2026-03-15)


### Performance

* fast benchmark suite under 2 minutes ([#236](https://github.com/andymai/brepkit/issues/236)) ([18d6f6c](https://github.com/andymai/brepkit/commit/18d6f6c13e9f8a4a0c4f066c9b2fe961906616ea))
* switch release opt-level from "z" to 3 (perf [#1](https://github.com/andymai/brepkit/issues/1)) ([#234](https://github.com/andymai/brepkit/issues/234)) ([7691423](https://github.com/andymai/brepkit/commit/769142358b1bbca35177a2e55a2105a10f04c1aa))

## [2.3.0](https://github.com/andymai/brepkit/compare/v2.2.0...v2.3.0) (2026-03-15)


### Features

* **boolean:** improve surface preservation in mesh boolean ([#30](https://github.com/andymai/brepkit/issues/30)) ([#231](https://github.com/andymai/brepkit/issues/231)) ([d3dd4d8](https://github.com/andymai/brepkit/commit/d3dd4d86fabb9fe7c06ea8f0e358cf38b774cefa))
* SSI turning point continuation + smooth surface normals ([#32](https://github.com/andymai/brepkit/issues/32), [#36](https://github.com/andymai/brepkit/issues/36)) ([#229](https://github.com/andymai/brepkit/issues/229)) ([e34e2e5](https://github.com/andymai/brepkit/commit/e34e2e5dc08421cb6234ecbd27b1f4a84c74ec0f))
* validate SSI curves + G1 fillet chain propagation ([#34](https://github.com/andymai/brepkit/issues/34), [#37](https://github.com/andymai/brepkit/issues/37)) ([#228](https://github.com/andymai/brepkit/issues/228)) ([17c09cd](https://github.com/andymai/brepkit/commit/17c09cd2c0d686fcd1045b6e3e01398d717ddf77))


### Bug Fixes

* **fillet:** correct vertex blend spherical cap geometry ([#25](https://github.com/andymai/brepkit/issues/25), closes [#26](https://github.com/andymai/brepkit/issues/26)) ([#227](https://github.com/andymai/brepkit/issues/227)) ([f361e60](https://github.com/andymai/brepkit/commit/f361e6006b29a02d6ae88766e2b9454a0e38ec14))

## [2.2.0](https://github.com/andymai/brepkit/compare/v2.1.0...v2.2.0) (2026-03-14)


### Features

* **tessellate:** watertight cylinder tessellation ([#23](https://github.com/andymai/brepkit/issues/23)) ([#224](https://github.com/andymai/brepkit/issues/224)) ([dc09220](https://github.com/andymai/brepkit/commit/dc092207e425e5ec9603c8f2415d6f058197fb62))


### Bug Fixes

* **boolean+tessellate:** watertight cone tessellation ([#23](https://github.com/andymai/brepkit/issues/23)) ([#225](https://github.com/andymai/brepkit/issues/225)) ([daad8c1](https://github.com/andymai/brepkit/commit/daad8c1913253edd8454714573436f7b7efaa432))

## [2.1.0](https://github.com/andymai/brepkit/compare/v2.0.0...v2.1.0) (2026-03-14)


### Features

* **wasm:** add wasm-macros proc macro crate for panic safety ([50f35c9](https://github.com/andymai/brepkit/commit/50f35c95cd1ee58274ae475313d4d6e4f67ce3ea))


### Bug Fixes

* **deps:** migrate tsify-next to tsify (RUSTSEC-2025-0048) ([#223](https://github.com/andymai/brepkit/issues/223)) ([dac1a82](https://github.com/andymai/brepkit/commit/dac1a82e99bab6c30725d948f217756c247e769c))
* **wasm:** address PR review comments ([8fdc7ea](https://github.com/andymai/brepkit/commit/8fdc7ea3a3b76aea1327a8c2b3de1ca12f458ca4))
* **wasm:** address second round of PR review comments ([88ab36a](https://github.com/andymai/brepkit/commit/88ab36a9c7aaf2715dba2bdb3060cce9df5f08e3))

## [2.0.0](https://github.com/andymai/brepkit/compare/v1.3.3...v2.0.0) (2026-03-14)


### ⚠ BREAKING CHANGES

* **operations:** makeBox now extends from (0,0,0) to (dx,dy,dz) instead of being centered at origin (-dx/2 to +dx/2).

### Features

* add checkpoint/restore for topology snapshots ([#153](https://github.com/andymai/brepkit/issues/153)) ([3fab83d](https://github.com/andymai/brepkit/commit/3fab83d607a5330cbbca6d69bcdd807cca6ed550))
* add Phase 1 foundation for OCCT feature parity ([41aca1d](https://github.com/andymai/brepkit/commit/41aca1df884e4940ab1b64cbfc20dc7142a1f69f))
* add production GCS (Geometric Constraint Solver) ([#154](https://github.com/andymai/brepkit/issues/154)) ([9a48cb9](https://github.com/andymai/brepkit/commit/9a48cb943c460e8a6c65debc7cfc4dd9c483a8d4))
* add relative tolerance for scale-aware comparisons ([#122](https://github.com/andymai/brepkit/issues/122)) ([6c748cc](https://github.com/andymai/brepkit/commit/6c748cc48cab5a3542793c24c97afb7a59b31e38))
* analytic ray-surface classify (Phase 4A) ([#200](https://github.com/andymai/brepkit/issues/200)) ([2f82ada](https://github.com/andymai/brepkit/commit/2f82ada334a0600380db5f87c080afbee1a523d8))
* analytic sphere boolean with O(1) classification ([#89](https://github.com/andymai/brepkit/issues/89)) ([327d0f2](https://github.com/andymai/brepkit/commit/327d0f25227e6464ff086be236d1e253feb71d8a))
* **bench:** add unified brepkit vs OCCT benchmark comparison ([fc436ac](https://github.com/andymai/brepkit/commit/fc436acf85578059db61ffdbeec30efc89313fa6))
* **boolean:** enable analytic-analytic surface intersection in booleans ([#28](https://github.com/andymai/brepkit/issues/28)) ([c320111](https://github.com/andymai/brepkit/commit/c3201112d486e7c5d2d9b3567c05fe3fa4cbb27f))
* **boolean:** mixed-surface solid assembly (FaceSpec + assemble_solid_mixed) ([#19](https://github.com/andymai/brepkit/issues/19)) ([405236f](https://github.com/andymai/brepkit/commit/405236f2e119437c7ad1eef235d8259eb462ea48))
* **boolean:** P2.1 boolean reliability campaign ([#42](https://github.com/andymai/brepkit/issues/42)) ([6f6afb8](https://github.com/andymai/brepkit/commit/6f6afb81c75f0c565666c7aa0401e4d7fc3cda31))
* **chamfer,draft:** support solids with non-planar faces ([#24](https://github.com/andymai/brepkit/issues/24)) ([24e5bf1](https://github.com/andymai/brepkit/commit/24e5bf1f42f47168f372aba0b4b463756dcc94a2))
* cylinder-cylinder SSI + STEP reader for analytic surfaces ([#29](https://github.com/andymai/brepkit/issues/29)) ([f9e72d8](https://github.com/andymai/brepkit/commit/f9e72d81700edfdc52d79132411f750956097126))
* **cylinder:** STEP export, face-bounded tessellation, point projection ([#25](https://github.com/andymai/brepkit/issues/25)) ([7e55274](https://github.com/andymai/brepkit/commit/7e55274e1df95e0ff9b6ad5c77a4155ba1e61202))
* **extrude:** propagate inner wires (holes) through extrusion ([16e9fa5](https://github.com/andymai/brepkit/commit/16e9fa5ca49385787f5c199241c81796a1e60575))
* **extrude:** propagate inner wires through extrusion ([f456f55](https://github.com/andymai/brepkit/commit/f456f550da8cdc901e9f6f774067c9c6ca46e6b1))
* **extrude:** support NURBS profile faces with exact surface translation ([#18](https://github.com/andymai/brepkit/issues/18)) ([6f9afe0](https://github.com/andymai/brepkit/commit/6f9afe0d0ba8981d73b5dcdf8eed72f45b76f011))
* **fillet:** add vertex blend patches at 3-edge corners ([#43](https://github.com/andymai/brepkit/issues/43)) ([02abf23](https://github.com/andymai/brepkit/commit/02abf23240f41c253c94826c194e330171911bb1))
* **fillet:** rolling-ball fillet with G1-continuous NURBS blend surfaces ([#11](https://github.com/andymai/brepkit/issues/11)) ([098966c](https://github.com/andymai/brepkit/commit/098966cd868d203b1131ea33897da9c198339e70))
* **fillet:** true variable-radius canal surface generation ([#30](https://github.com/andymai/brepkit/issues/30)) ([77ed278](https://github.com/andymai/brepkit/commit/77ed278daa6783c540a121e3e632d5849befec9a))
* **heal,validate:** P2.4 healing & validation hardening ([#44](https://github.com/andymai/brepkit/issues/44)) ([72a9dbd](https://github.com/andymai/brepkit/commit/72a9dbd1078fe3b205fc234edf8c3299e543248b))
* **heal:** comprehensive shape healing with wire gap closure and face cleanup ([#12](https://github.com/andymai/brepkit/issues/12)) ([a1b8e01](https://github.com/andymai/brepkit/commit/a1b8e01a63de1104be7c9980fce326828051e9ba))
* implement Phase 1 roadmap items (P1.1, P1.3, P1.4, P1.6) ([#40](https://github.com/andymai/brepkit/issues/40)) ([4d14169](https://github.com/andymai/brepkit/commit/4d14169a05db7e70d886d0d05ea8e3195906d0a5))
* initialize brepkit workspace ([e516477](https://github.com/andymai/brepkit/commit/e516477b9823748262e681c4679cbc72a9b2ff73))
* **io,wasm:** add STL mesh import and WASM bindings for IO ([347fb69](https://github.com/andymai/brepkit/commit/347fb6901aa49dbfcef7de2b77552367eacc6ca5))
* **io,wasm:** implement 3MF export with tessellation pipeline ([0557961](https://github.com/andymai/brepkit/commit/0557961288ee4451e813c7b5a139e612311ed826))
* **io:** add glTF 2.0 binary (.glb) writer ([e292970](https://github.com/andymai/brepkit/commit/e292970411a5c095f21138065121d4870aa4e501))
* **io:** add glTF binary (.glb) reader ([e1c029e](https://github.com/andymai/brepkit/commit/e1c029ec717b430bbbaf0d757dfa51e3740c87ed))
* **io:** add IGES reader for B-Rep geometry import ([d6de44e](https://github.com/andymai/brepkit/commit/d6de44e9f49a222600abd45ceaafbee922589540))
* **io:** add IGES writer for B-Rep geometry export ([34d86c2](https://github.com/andymai/brepkit/commit/34d86c2594cdc8a40e36a36d897c087a5282e862))
* **io:** add OBJ (Wavefront) reader and writer ([f944629](https://github.com/andymai/brepkit/commit/f944629745d5a47ba81b8d773163374c22ebca9c))
* **io:** add PLY reader and writer (ASCII + binary) ([4c96f6a](https://github.com/andymai/brepkit/commit/4c96f6aa85a92e97a608badc1291bc4b858e9bfa))
* **io:** add STL export support (binary and ASCII) ([194324e](https://github.com/andymai/brepkit/commit/194324e859511408d543750ccf4423f7e43b2145))
* **io:** implement STEP reader (AP203 basic) ([1ffbe31](https://github.com/andymai/brepkit/commit/1ffbe31fccfc96e4993062f394a49201f55a4247))
* **io:** implement STL reader, 3MF reader, and STEP writer ([d4e3834](https://github.com/andymai/brepkit/commit/d4e3834449eb96c10671675c9995fd7777e176f0))
* **io:** STEP NURBS import + edge curve dispatch + adaptive analytic SSI ([c7c4fd5](https://github.com/andymai/brepkit/commit/c7c4fd5aa017c249d4a2c62713f868ba80c94e2e))
* **io:** STEP reader for NURBS surfaces, curves + edge geometry dispatch ([b3f90b8](https://github.com/andymai/brepkit/commit/b3f90b8c1803ebe9def7784f121e7a4b9074e825))
* **loft:** smooth NURBS surface loft through multiple profiles ([#14](https://github.com/andymai/brepkit/issues/14)) ([c698b82](https://github.com/andymai/brepkit/commit/c698b82d127e9a70c6777a65e872cdc91fc5e2c5))
* **math:** add analytic curve types (Line3D, Circle3D, Ellipse3D) ([804ecdf](https://github.com/andymai/brepkit/commit/804ecdf2efcb88fae528d714b9e11526a2261951))
* **math:** add NURBS curve arc length, curvature, and domain queries ([d687085](https://github.com/andymai/brepkit/commit/d687085e930d206f4d34c5f5842e4c1d1538df95))
* **math:** add NURBS curve fitting (interpolation and approximation) ([9ea6eb7](https://github.com/andymai/brepkit/commit/9ea6eb7ed69b2c00519652fdeaaebd904a115b29))
* **math:** add NURBS surface fitting from point grid ([2013f37](https://github.com/andymai/brepkit/commit/2013f37adcaef0e7e2accf538cf4bcb11a17d014))
* **math:** add NURBS-NURBS surface intersection ([dc9129a](https://github.com/andymai/brepkit/commit/dc9129aebe2632e7d940bd68b75d22b2f4b551f1))
* **math:** add point projection onto NURBS curves and surfaces ([5d32edb](https://github.com/andymai/brepkit/commit/5d32edbb495cfdd61560c303e68689a295ab7255))
* **math:** add surface-surface and line-surface intersection ([4abc4ff](https://github.com/andymai/brepkit/commit/4abc4ff7e1142465ca30226ca25dfe1944427c69))
* **math:** analytical cone/torus point projection + remove grid search fallback ([f520654](https://github.com/andymai/brepkit/commit/f5206549101a3aae42bc7b5c7b51994c35845d3b))
* **math:** analytical cone/torus projection, ~1000x faster SSI marching ([4686b52](https://github.com/andymai/brepkit/commit/4686b5266bc48e350a93a8602ab0c8930f4206ce))
* **math:** implement full brepkit-math foundation ([7accbc4](https://github.com/andymai/brepkit/commit/7accbc477c71cce0f75a77f8a94cf136e60cbe4e))
* **math:** second-order curvature analysis for SSI tangential intersections ([#21](https://github.com/andymai/brepkit/issues/21)) ([b7b7a7a](https://github.com/andymai/brepkit/commit/b7b7a7a655097493d2bd3e9bb94fcc501f519465))
* **nurbs_boolean:** CDT-based face splitting replaces polygon clipping ([#31](https://github.com/andymai/brepkit/issues/31)) ([5f8c937](https://github.com/andymai/brepkit/commit/5f8c937b01c9fa7bd4623ec772692ae394f19dda))
* **nurbs_boolean:** correct CDT region extraction + adaptive SSI marching ([a9517d2](https://github.com/andymai/brepkit/commit/a9517d251895a12f5999328ddfd41ed12aa6fa3d))
* **nurbs_boolean:** correct CDT region extraction + adaptive SSI marching ([d8cbc89](https://github.com/andymai/brepkit/commit/d8cbc891bc1f0568781798e5fe52e0c6c4a7481e))
* **offset_face:** exact analytic surface offset for Cylinder/Cone/Sphere/Torus ([#17](https://github.com/andymai/brepkit/issues/17)) ([28c9044](https://github.com/andymai/brepkit/commit/28c9044c436b8346eb0d9fe8f938d47ff59649f3))
* **offset:** proper 3-plane intersection offset with volume validation ([#16](https://github.com/andymai/brepkit/issues/16)) ([aa77d3a](https://github.com/andymai/brepkit/commit/aa77d3a3bb25251d2426f95aba828e4b15013b64))
* **operations,wasm:** add edge/wire/face length measurement ([f858e83](https://github.com/andymai/brepkit/commit/f858e8336a13a8a25984cde9200eda3c0f540c84))
* **operations,wasm:** implement chamfer and expose boolean bindings ([469e437](https://github.com/andymai/brepkit/commit/469e4371e4793359c7cfffc082cc7d3e21c64b3b))
* **operations,wasm:** implement revolve operation with NURBS tessellation ([a34bb1c](https://github.com/andymai/brepkit/commit/a34bb1c5ffc1776207390a505132f03b03c87d67))
* **operations,wasm:** implement sweep operation along NURBS paths ([f5c9417](https://github.com/andymai/brepkit/commit/f5c9417fec5a94006cdd340b25ebe8b2659d4642))
* **operations:** add 2D constraint solver for sketch mode ([2212d55](https://github.com/andymai/brepkit/commit/2212d554522a65731584280d63b36e9875fcb76f))
* **operations:** add advanced pipe sweep with scaling and contact modes ([0bef92e](https://github.com/andymai/brepkit/commit/0bef92ea037a97ec1def9a65f19cb338f44587e5))
* **operations:** add assembly management with positioned components ([969fc83](https://github.com/andymai/brepkit/commit/969fc832f10600554433a4c2acaa0c695197096a))
* **operations:** add compound operations (explode, fuse_all, bbox) ([04558ec](https://github.com/andymai/brepkit/commit/04558ec0a7e4c25b7466760f8565ebd2d5d901b7))
* **operations:** add defeaturing (feature removal for simulation) ([7120d34](https://github.com/andymai/brepkit/commit/7120d342c5dcd19f7a86c082f91aa5ae33458f74))
* **operations:** add distance measurement (point-to-solid, solid-to-solid) ([ac8af03](https://github.com/andymai/brepkit/commit/ac8af033d302ad0e8cc93c91bcf4dec17874d619))
* **operations:** add draft angle operation for mold taper ([f35759a](https://github.com/andymai/brepkit/commit/f35759a19b66e920241d9bbea40e2de33dd9bdb7))
* **operations:** add evolution tracking for boolean operations ([#4](https://github.com/andymai/brepkit/issues/4)) ([3c2ced9](https://github.com/andymai/brepkit/commit/3c2ced9e59ebc80bff4e275b28e159041a66d7e3))
* **operations:** add exact NURBS boolean foundation with SSI + pcurves ([719a966](https://github.com/andymai/brepkit/commit/719a9669fcae9949dbd280e1051b5c24459f401b))
* **operations:** add face offset operation; update IO module exports ([8e4c26c](https://github.com/andymai/brepkit/commit/8e4c26cd85f0cc1e404fc3176583fdd25475d9c7))
* **operations:** add face thicken; fix review issues ([1fc7f52](https://github.com/andymai/brepkit/commit/1fc7f5295bc539587c9385d52f5fee04fe7dc115))
* **operations:** add feature recognition for B-Rep solids ([4a7dc2f](https://github.com/andymai/brepkit/commit/4a7dc2fb70c126e3a7a9223e9f7758d470b38320))
* **operations:** add helical sweep for thread/spring geometry ([258e5dd](https://github.com/andymai/brepkit/commit/258e5dd23bb71b031706053fa017f06e565e55a1))
* **operations:** add linear and circular pattern operations ([c8c5e0c](https://github.com/andymai/brepkit/commit/c8c5e0c96a4f9eca74b8308f15e3b5730d70a95a))
* **operations:** add pipe sweep with optional scaling guide ([273efed](https://github.com/andymai/brepkit/commit/273efed9109dae555f287e8c012522dcd1f12bf7))
* **operations:** add point-in-solid classification ([ef08826](https://github.com/andymai/brepkit/commit/ef08826ff83f9e69d026894cdf8d4cfe0a470a4b))
* **operations:** add primitives, section, and loft operations ([28a5918](https://github.com/andymai/brepkit/commit/28a591873dd69267b2e1dcf0472326411d1cb7f1))
* **operations:** add solid copy and mirror operations ([5164c1b](https://github.com/andymai/brepkit/commit/5164c1b862bfbc7c3a80e0dcf9d0838355e3c452))
* **operations:** add solid offset and Coons patch face filling ([5180f7e](https://github.com/andymai/brepkit/commit/5180f7e0b1e31a399e903d040bd04120cdee137c))
* **operations:** add solid split operation (cut by plane) ([31ece14](https://github.com/andymai/brepkit/commit/31ece1491122ca186a2149ca05c2b93844b3de7b))
* **operations:** add solid validation and vertex healing ([ab0c5ca](https://github.com/andymai/brepkit/commit/ab0c5cab192affddb9bab444fd12c89598bb8e9e))
* **operations:** add topology sewing (merge loose faces into shells) ([ae2e178](https://github.com/andymai/brepkit/commit/ae2e178dc06758dc1e908159a5f3c547316ce36c))
* **operations:** add variable-radius fillet with radius laws ([3a723ce](https://github.com/andymai/brepkit/commit/3a723ce4676c01f21bf777c0c1e7423c5c559c1d))
* **operations:** add wire offset (2D parallel curves) ([1875c1b](https://github.com/andymai/brepkit/commit/1875c1b79de4db6c6c926861c66b5e6d56c312cb))
* **operations:** enable boolean operations on NURBS solids ([fff5e09](https://github.com/andymai/brepkit/commit/fff5e09e477678e075a812f46e17cfc95481f21f))
* **operations:** exact analytic booleans preserving surface types ([e9e4a40](https://github.com/andymai/brepkit/commit/e9e4a40eeabb5f997455079212b186d61fe42705))
* **operations:** exact analytic booleans preserving surface types ([b110646](https://github.com/andymai/brepkit/commit/b11064666fcdf2fbc81aecdb2e563d27de1acafe))
* **operations:** expand shape healing pipeline ([443b7c9](https://github.com/andymai/brepkit/commit/443b7c93960f4b75ae9f44311c5ab806c7c0b133))
* **operations:** extend section operation to support NURBS faces ([091154f](https://github.com/andymai/brepkit/commit/091154f31aae1595702d431578279c96f1bc9f7f))
* **operations:** fillet radius validation against analytic face curvature ([#24](https://github.com/andymai/brepkit/issues/24)) ([#203](https://github.com/andymai/brepkit/issues/203)) ([ce0bf5a](https://github.com/andymai/brepkit/commit/ce0bf5ad27605aab79955cc1a7f6786249e46d66))
* **operations:** implement boolean operations for planar faces ([12371bc](https://github.com/andymai/brepkit/commit/12371bc2a5189ed5129e1842cf022620aaf87a94))
* **operations:** implement NURBS face splitting along trim curves ([d5ac8cd](https://github.com/andymai/brepkit/commit/d5ac8cd4e6b934c8f45f2cbebdc023ee00afaa89))
* **operations:** implement shell/offset and real fillet operations ([68e41fc](https://github.com/andymai/brepkit/commit/68e41fc6cc6f36c646ded2aa16e2afe9705c4163))
* **operations:** place makeBox corner at origin for OCCT compat ([#2](https://github.com/andymai/brepkit/issues/2)) ([da6e5c1](https://github.com/andymai/brepkit/commit/da6e5c1850fb7c516f741722aa0cc6f45a0b4b72))
* **operations:** replace fan triangulation with ear-clipping ([d122657](https://github.com/andymai/brepkit/commit/d122657f7af9972b4c7fe909aac8d2659d9fd9f3))
* **operations:** support closed-path sweep ([#68](https://github.com/andymai/brepkit/issues/68)) ([b965c60](https://github.com/andymai/brepkit/commit/b965c60f72135df4ff0ce6e76b270e83f52a8549))
* performance optimizations — packed mesh transfer, fused copy+transform, analytic boolean fast path ([fd1ff7b](https://github.com/andymai/brepkit/commit/fd1ff7b554e1f48da0d97ea486630bbdb7fafe4f))
* **primitives:** share topological edges between lateral and cap faces ([#10](https://github.com/andymai/brepkit/issues/10)) ([0028667](https://github.com/andymai/brepkit/commit/002866752a621e957215ba4ea8cfd6041ec50e58))
* **revolve,tessellate:** inner wire propagation + curvature-adaptive analytic tessellation ([13de843](https://github.com/andymai/brepkit/commit/13de8434098edc2609cc99b92abc9f1068392b99))
* **revolve,tessellate:** inner wire propagation + curvature-adaptive tessellation ([806c4ad](https://github.com/andymai/brepkit/commit/806c4addeb407625e27d0271c6a9d0e94db826f7))
* **shell_op:** support non-planar faces via offset_face + FaceSpec ([#22](https://github.com/andymai/brepkit/issues/22)) ([bf5eb6f](https://github.com/andymai/brepkit/commit/bf5eb6f2dab6f686d7924799ecff0ab9d832aa5e))
* **split:** preserve non-planar faces when splitting solids ([#23](https://github.com/andymai/brepkit/issues/23)) ([4a30fc0](https://github.com/andymai/brepkit/commit/4a30fc09fc3d1ff2fd476db65b31266e9d424610))
* **sweep,pipe:** propagate inner wires through all sweep variants ([2bffed0](https://github.com/andymai/brepkit/commit/2bffed0eeef26ad2a4eb04eb947ff5dd68f5c99c))
* **sweep,pipe:** propagate inner wires through all sweep variants ([2df9cea](https://github.com/andymai/brepkit/commit/2df9cea82c67e3696fc036fb64c36b6babaec039))
* **sweep,wasm:** smooth NURBS sweep + WASM bindings for loftSmooth/sweepSmooth ([#15](https://github.com/andymai/brepkit/issues/15)) ([9741de3](https://github.com/andymai/brepkit/commit/9741de3023b12c1a5075fc373aa0672e4f50d8a6))
* **tessellate:** curvature-adaptive NURBS subdivision with sag + edge metrics ([#13](https://github.com/andymai/brepkit/issues/13)) ([b6fe516](https://github.com/andymai/brepkit/commit/b6fe516136d5d2e435bb8ffe954bdaf02579199f))
* **tessellate:** watertight solid tessellation with shared edge vertices ([#9](https://github.com/andymai/brepkit/issues/9)) ([25e2a17](https://github.com/andymai/brepkit/commit/25e2a176978b0f3fc8c50c6713b39a18ad244859))
* **thicken:** support NURBS and analytic surface faces ([#20](https://github.com/andymai/brepkit/issues/20)) ([56a4c07](https://github.com/andymai/brepkit/commit/56a4c0743d171e684695850f31547119efc6a639))
* **topology,operations:** add Topology context and implement first operations ([b60818d](https://github.com/andymai/brepkit/commit/b60818df95e77d3ea67d6f7a0a16fe2b9059c7df))
* **topology:** add builder utilities for edges, wires, and faces ([d7fc297](https://github.com/andymai/brepkit/commit/d7fc297123cb067a8ef467fc1ed68367291bb353))
* **topology:** add CompSolid entity type ([f8c8847](https://github.com/andymai/brepkit/commit/f8c88476e7f9d19a9def0326ce3845bdd26ce16d))
* **topology:** add explorer/query API; fix section threshold bug ([e0d145d](https://github.com/andymai/brepkit/commit/e0d145daabfe9fc290a5da0180e2542da198e226))
* **wasm:** add BrepKernel WASM bindings for JS API ([b399c02](https://github.com/andymai/brepkit/commit/b399c027662b02c05751abb870b4d95df917e3c1))
* **wasm:** add distance, sewing WASM bindings ([4f6ba5f](https://github.com/andymai/brepkit/commit/4f6ba5f471977fa113edfed3a393541d756e9a41))
* **wasm:** add liftCurve2dToPlane binding ([#197](https://github.com/andymai/brepkit/issues/197)) ([7f2320c](https://github.com/andymai/brepkit/commit/7f2320c4ae3ad20aa83a616e2bf675060f9bc493))
* **wasm:** add makeTangentArc3d binding ([#198](https://github.com/andymai/brepkit/issues/198)) ([766f54e](https://github.com/andymai/brepkit/commit/766f54e86e8ba3a23e97f96edb33e686c58c6c0a))
* **wasm:** add semantic APIs for shape orientation and reversal ([#5](https://github.com/andymai/brepkit/issues/5)) ([d6561da](https://github.com/andymai/brepkit/commit/d6561dad4c6c95fc2db136f2815fba0379a30895))
* **wasm:** add split, draft, and pipe WASM bindings ([7a36e1b](https://github.com/andymai/brepkit/commit/7a36e1b986c5675ca3d3666d07c66b311fb40341))
* **wasm:** add STL export, copy, mirror, and pattern bindings ([7c1e43d](https://github.com/andymai/brepkit/commit/7c1e43df4bdaeb38d997f7ab9ef6dbe6fdb88442))
* **wasm:** add topology query bindings; fix review issues ([d05f03e](https://github.com/andymai/brepkit/commit/d05f03e3bb66bc7397784b01391a1b76eaa0fcdd))
* **wasm:** expose primitives, section, loft, shell, chamfer, fillet bindings ([51101f5](https://github.com/andymai/brepkit/commit/51101f5b2330055e314ac76dee4a940562659b2f))
* **wasm:** feature-gate IO for core-only bundle under 400KB ([#46](https://github.com/andymai/brepkit/issues/46)) ([b3d72eb](https://github.com/andymai/brepkit/commit/b3d72ebda3fb0ab7cd47e45fbefa394b57f6f76e))
* **wasm:** topology traversal exports for compounds, shells, wires ([#1](https://github.com/andymai/brepkit/issues/1)) ([ed38d5d](https://github.com/andymai/brepkit/commit/ed38d5d1955fd936c9cded9f03cc7596461fa4b5))
* xtask WASM build pipeline with validation and smoke test ([#81](https://github.com/andymai/brepkit/issues/81)) ([9595615](https://github.com/andymai/brepkit/commit/95956155fd14f3200c9b230a9fa2ef7bbe970ba6))


### Bug Fixes

* add Cone classifier and fix false coplanar detection ([#140](https://github.com/andymai/brepkit/issues/140)) ([4755334](https://github.com/andymai/brepkit/commit/4755334c2c1d77295fc70a24ded545130e5e1de0))
* add Newton correction to SSI marching method ([#143](https://github.com/andymai/brepkit/issues/143)) ([4cd18bf](https://github.com/andymai/brepkit/commit/4cd18bf71cf642a8aacb6a5c812c8555630bde56))
* address 110 brepjs-wasm test failures across 12 categories ([#74](https://github.com/andymai/brepkit/issues/74)) ([df31ae4](https://github.com/andymai/brepkit/commit/df31ae4f6c1ef4e3346a24804836bc463345ce9d))
* address code review issues; add WASM bindings for IGES/helix ([2be8ba0](https://github.com/andymai/brepkit/commit/2be8ba0932123b841946f034ebb74fa879eff5a5))
* address outstanding PR review comments ([#94](https://github.com/andymai/brepkit/issues/94)) ([483d990](https://github.com/andymai/brepkit/commit/483d990537c5be9ec0c0138976538c5731f1ba47))
* architecture improvements — curved fillets, NURBS boolean, SoS predicates ([#114](https://github.com/andymai/brepkit/issues/114)) ([5fdcd58](https://github.com/andymai/brepkit/commit/5fdcd58be0f1809fcb2d54430fc3aae7bb073927))
* boolean robustness — multi-ray classification, coplanar handling, exact predicates ([#108](https://github.com/andymai/brepkit/issues/108)) ([82d45c8](https://github.com/andymai/brepkit/commit/82d45c81773cd0a0b232713a83c4fc111a595f31))
* brepjs compatibility fixes across geometry and operations ([#76](https://github.com/andymai/brepkit/issues/76)) ([f17f392](https://github.com/andymai/brepkit/commit/f17f3929b7182ad2a4d689c6b815d9e6225aecf2))
* **ci:** update deny.toml for cargo-deny v0.19 ([682b89f](https://github.com/andymai/brepkit/commit/682b89f50685db04090576eda00745f4219c3080))
* **ci:** use GitHub App token for release-please ([#58](https://github.com/andymai/brepkit/issues/58)) ([462d6c4](https://github.com/andymai/brepkit/commit/462d6c434721f5e4fe8150112a1d00f2e6e53d5f))
* compound extrude winding + relaxed validation for brepjs compat ([#160](https://github.com/andymai/brepkit/issues/160)) ([bfe8f91](https://github.com/andymai/brepkit/commit/bfe8f9170500d7bae84755ff88e30c73279551c4))
* compute cylinder band normal from surface point, not centroid ([#92](https://github.com/andymai/brepkit/issues/92)) ([24f52ee](https://github.com/andymai/brepkit/commit/24f52ee6703582fda742c00825d7f4ec621b48a1))
* cone classifier uses vertex radii instead of wrong apex ([c010dc3](https://github.com/andymai/brepkit/commit/c010dc3b59a42e23c1ded90ae825a5bf981664dc))
* cone nappe direction and cylinder-box test geometry ([#137](https://github.com/andymai/brepkit/issues/137)) ([7fbf774](https://github.com/andymai/brepkit/commit/7fbf774f03139dfc6fb9bb7834953f4b820234f6))
* cone parameterization, STEP face orientation, angular range ([#148](https://github.com/andymai/brepkit/issues/148)) ([1ddfed3](https://github.com/andymai/brepkit/commit/1ddfed331aad8ba5cd8e7ec9970df20275133c81))
* consolidate boolean edges and prevent fillet panic corruption ([#106](https://github.com/andymai/brepkit/issues/106)) ([7c5588a](https://github.com/andymai/brepkit/commit/7c5588a2660d938ca4a347c3114f6d146faa3f0b))
* deduplicate edges in analytic boolean for proper adjacency ([9a09ff7](https://github.com/andymai/brepkit/commit/9a09ff70bf7f94fe63c4bbb1846197c6f389b2f9))
* deep robustness — polygon clipping, Newton singularity, fat line signs, CSI ([#113](https://github.com/andymai/brepkit/issues/113)) ([2337aab](https://github.com/andymai/brepkit/commit/2337aab2e2c87e782dae02dc58f1c5632d6d8b6e))
* exclude non-code paths from release-please version bumps ([#54](https://github.com/andymai/brepkit/issues/54)) ([bac08ce](https://github.com/andymai/brepkit/commit/bac08ce3a9076ccf98a7a3ec2a0f97c2036a8970))
* fillet robustness — edge curves, rational arcs, validation, spherical blends ([#112](https://github.com/andymai/brepkit/issues/112)) ([d69391e](https://github.com/andymai/brepkit/commit/d69391efa5804c0a1fbfec7c8f344b9fc790facb))
* fillet tolerates non-manifold edges from boolean results ([#96](https://github.com/andymai/brepkit/issues/96)) ([b64caa8](https://github.com/andymai/brepkit/commit/b64caa81b93e023a3121f59a10682c6fef73ca78))
* fillet/chamfer side-face corner trimming produces closed shells ([#132](https://github.com/andymai/brepkit/issues/132)) ([14f060d](https://github.com/andymai/brepkit/commit/14f060dd4a3e1fd42a0c04c54da4d8817fa5742b))
* handle CW-wound profiles in extrude, sweep, pipe, revolve ([#184](https://github.com/andymai/brepkit/issues/184)) ([ee1f5d6](https://github.com/andymai/brepkit/commit/ee1f5d6f9ad44f07164a2fb2807cd620f3df6dd3))
* harden operation tests with volume/area assertions and fix extrude inner-wall normals ([#150](https://github.com/andymai/brepkit/issues/150)) ([c6b54b5](https://github.com/andymai/brepkit/commit/c6b54b553c257c595d651d175a407f316934b078))
* loft winding detection + wireframe edge filtering ([#182](https://github.com/andymai/brepkit/issues/182)) ([5507f55](https://github.com/andymai/brepkit/commit/5507f55012ce833d404af0b327491cbebdefd298))
* **math:** harden GCS entity snapshot and QR norm downdate ([#214](https://github.com/andymai/brepkit/issues/214)) ([afba6aa](https://github.com/andymai/brepkit/commit/afba6aa23cefcdec40271afb46ba478c8067b5dc))
* **math:** harden Newton solvers near surface singularities (poles, apex) ([#206](https://github.com/andymai/brepkit/issues/206)) ([cd6d1bb](https://github.com/andymai/brepkit/commit/cd6d1bb2a1f49e1cfdfb7c9721048f07b66045a7))
* **math:** harden Newton solvers with unified tolerance and convergence ([#215](https://github.com/andymai/brepkit/issues/215)) ([c8f6343](https://github.com/andymai/brepkit/commit/c8f634375fd57b46f098bbb6467f9aed9bfdb44a))
* **math:** scale-relative Mat4 inverse singularity threshold ([#210](https://github.com/andymai/brepkit/issues/210)) ([ae66729](https://github.com/andymai/brepkit/commit/ae66729eb09e81e5c6ccd8dca0a03939fec58a65))
* **measure:** analytic volume for sphere, cylinder, cone, torus ([#62](https://github.com/andymai/brepkit/issues/62)) ([368ec48](https://github.com/andymai/brepkit/commit/368ec4873c09285e6973d0070482781275533127))
* NURBS intersection foundation — periodic surfaces, 4D Newton, overlap detection ([#109](https://github.com/andymai/brepkit/issues/109)) ([82c3b95](https://github.com/andymai/brepkit/commit/82c3b95d3e57a7193875334dd895989e1d07ccad))
* **operations:** analytic boolean for contained curves ([#65](https://github.com/andymai/brepkit/issues/65)) ([49a7568](https://github.com/andymai/brepkit/commit/49a7568236ef8e621e2aa495e29250478eaa0e8c))
* **operations:** fix intersect(box, sphere) 3400× perf regression ([#55](https://github.com/andymai/brepkit/issues/55)) ([5fd0fcc](https://github.com/andymai/brepkit/commit/5fd0fcc119be1c6f38d1e8196503799e51428bbd))
* **operations:** robustness sprint — concave booleans, analytic area, vertex merge, healing ([#202](https://github.com/andymai/brepkit/issues/202)) ([ac5976b](https://github.com/andymai/brepkit/commit/ac5976b5b417a3d500c933988852f9e58b04fac1))
* release-please and npm publish configuration ([#52](https://github.com/andymai/brepkit/issues/52)) ([f6726f1](https://github.com/andymai/brepkit/commit/f6726f1beedbef3ab417912535aff09788146742))
* resolve boolean open-shell bugs via boundary edge refinement ([#130](https://github.com/andymai/brepkit/issues/130)) ([f7caef9](https://github.com/andymai/brepkit/commit/f7caef9bd535c4434a87e23973ed1bc279d8e913))
* shell bbox expansion + analytic volume for boolean parity ([#196](https://github.com/andymai/brepkit/issues/196)) ([65a358a](https://github.com/andymai/brepkit/commit/65a358a2f1642107fdc71ed71daf83fcb412b1e1))
* shell operation improvements, cylinder AABB, tessellation, and volume accuracy ([#188](https://github.com/andymai/brepkit/issues/188)) ([d19d224](https://github.com/andymai/brepkit/commit/d19d2248dbdc83af2967d40ea2e0cf2dbcd4f811))
* sphere topology + CDT-constrained NURBS tessellation ([#50](https://github.com/andymai/brepkit/issues/50)) ([6c9b953](https://github.com/andymai/brepkit/commit/6c9b953011d73963f244403094753d3ab19c27f4))
* sphere-cylinder intersection and tangent-touch classification ([#145](https://github.com/andymai/brepkit/issues/145)) ([b00f3b7](https://github.com/andymai/brepkit/commit/b00f3b761d08edbaee918669123096b23d7fb8e2))
* split non-manifold edges after boolean assembly ([#139](https://github.com/andymai/brepkit/issues/139)) ([5e06ef2](https://github.com/andymai/brepkit/commit/5e06ef283f1b28f3cf4f6c65cc85d1dd0b1e7779))
* Sprint 8 — SSI perf, adaptive offsets, G1 fillets, algebraic SSI ([#115](https://github.com/andymai/brepkit/issues/115)) ([20b9943](https://github.com/andymai/brepkit/commit/20b99435f5735426291dbc8145af5ececd1e40f5))
* SSI branch detection and offset self-intersection trimming ([#120](https://github.com/andymai/brepkit/issues/120)) ([e287fd0](https://github.com/andymai/brepkit/commit/e287fd08eafad9da23ebf4b8e1bf47f2a0458e88))
* tessellation correctness — concave holes, analytic u_range, CDT, PCurves ([#110](https://github.com/andymai/brepkit/issues/110)) ([5ecd91e](https://github.com/andymai/brepkit/commit/5ecd91e2a22a33635abf40d1a64dc2c912866806))
* tessellation double-flip, validation false positives, torus topology ([#127](https://github.com/andymai/brepkit/issues/127)) ([4be7cff](https://github.com/andymai/brepkit/commit/4be7cff3f930044d9a444ff2a39594cb5f926fc4))
* Tier 1 critical fixes — SSI domains, STEP I/O, extrude surfaces ([#104](https://github.com/andymai/brepkit/issues/104)) ([14069fd](https://github.com/andymai/brepkit/commit/14069fdd69cff3d272c8fb68abc24dd0ffe6f911))
* use simple release type for cargo workspace compatibility ([#56](https://github.com/andymai/brepkit/issues/56)) ([3672800](https://github.com/andymai/brepkit/commit/3672800f5e9b61ee28acbc2566e241d9af31fd42))
* **validate:** support genus-1+ solids in Euler characteristic check ([ae7b51b](https://github.com/andymai/brepkit/commit/ae7b51b26820f6352427c6432b80dfd64c851d21))
* **validate:** support genus-1+ solids in Euler characteristic check ([897c312](https://github.com/andymai/brepkit/commit/897c312024b3f2fde0fd0d4cd24b61b5936b9361))
* **wasm:** align edge curve types, fix section, add wire ops ([#71](https://github.com/andymai/brepkit/issues/71)) ([3186285](https://github.com/andymai/brepkit/commit/3186285c8ec880387350894d35f248554e545371))
* **wasm:** face domain queries use actual wire bounds for cylinder/cone ([#26](https://github.com/andymai/brepkit/issues/26)) ([a9e696c](https://github.com/andymai/brepkit/commit/a9e696c137ad4589bd8866c8c8b8ea9649fbd0d4))
* **wasm:** use npm-expected repository URL format in Cargo.toml ([#51](https://github.com/andymai/brepkit/issues/51)) ([97ea812](https://github.com/andymai/brepkit/commit/97ea812893b0a0fadd6d388a04f3d6a48203eeb3))


### Performance

* 10x faster tessellation for cylinder/cone faces ([#180](https://github.com/andymai/brepkit/issues/180)) ([3e9b792](https://github.com/andymai/brepkit/commit/3e9b79252cdc15aa7fb2c8c906ba1844c6bf5d63))
* AABB pre-filter + analytic classifier early exit (2.3x fuse) ([#181](https://github.com/andymai/brepkit/issues/181)) ([67b0105](https://github.com/andymai/brepkit/commit/67b010560d50c27a57be7edba9d357ef9183ff97))
* AABB spatial filtering + compound_cut for batch boolean operations ([#168](https://github.com/andymai/brepkit/issues/168)) ([f4fe924](https://github.com/andymai/brepkit/commit/f4fe924f0c0628b6f5dad9db7977fe0df3b2afd7))
* AABB spatial filtering + compound_cut for batch boolean operations ([#170](https://github.com/andymai/brepkit/issues/170)) ([88bbdd6](https://github.com/andymai/brepkit/commit/88bbdd605d97da405e6dbba1dbbe88379ac615b0))
* algorithmic optimizations for booleans, CDT, and tessellation ([#102](https://github.com/andymai/brepkit/issues/102)) ([a7383e8](https://github.com/andymai/brepkit/commit/a7383e82b3553c989e0c4c1fef118b10d36a031c))
* boolean engine optimizations - inline AABB, pre-allocate, reduce curve samples ([#167](https://github.com/andymai/brepkit/issues/167)) ([526ccb7](https://github.com/andymai/brepkit/commit/526ccb7bc2aa0ec8a94fc1ee8c8ddc64cceb8e69))
* BVH buffer reuse, HashMap pre-sizing, shared-boundary fuse ([#176](https://github.com/andymai/brepkit/issues/176)) ([648d3da](https://github.com/andymai/brepkit/commit/648d3da6d6726742237bd02e8ea4597568061fa8))
* CDT batch split_face for compound_cut (10-50x honeycomb) ([#177](https://github.com/andymai/brepkit/issues/177)) ([cd24361](https://github.com/andymai/brepkit/commit/cd2436124fddafac45233a43e7a876ad1194fade))
* compound_cut raycast + ConvexPolyhedron classifier (8.4x honeycomb) ([#174](https://github.com/andymai/brepkit/issues/174)) ([bab38dd](https://github.com/andymai/brepkit/commit/bab38dd560cef5e889c0f469abcb25f0d181fe30))
* fix algorithmic bottlenecks — test suite 370s → 9s ([#125](https://github.com/andymai/brepkit/issues/125)) ([27ae79f](https://github.com/andymai/brepkit/commit/27ae79f2eb9ac5bec2d36f36bdce85ecd04bc774))
* fix intersect(box,sphere) benchmark panic ([#45](https://github.com/andymai/brepkit/issues/45)) ([787e016](https://github.com/andymai/brepkit/commit/787e01627f54078134e34b7b64c70fa6a3b46da7))
* hash grid + precomputed positions in refine_boundary_edges ([#178](https://github.com/andymai/brepkit/issues/178)) ([56da834](https://github.com/andymai/brepkit/commit/56da834bd0cf6f3c9cf7ed6dc93cc80cdb152440))
* preserve analytic surfaces through sequential booleans ([#98](https://github.com/andymai/brepkit/issues/98)) ([7923932](https://github.com/andymai/brepkit/commit/7923932149a29acd58536cdd82000d35dd0c8d08))
* reduce cylinder/cone tessellation by 10-160x ([#172](https://github.com/andymai/brepkit/issues/172)) ([0278b02](https://github.com/andymai/brepkit/commit/0278b028471045c02974bbdc297b36efceacb799))

## [1.3.3](https://github.com/andymai/brepkit/compare/v1.3.2...v1.3.3) (2026-03-14)


### Bug Fixes

* **math:** harden GCS entity snapshot and QR norm downdate ([#214](https://github.com/andymai/brepkit/issues/214)) ([afba6aa](https://github.com/andymai/brepkit/commit/afba6aa23cefcdec40271afb46ba478c8067b5dc))
* **math:** harden Newton solvers with unified tolerance and convergence ([#215](https://github.com/andymai/brepkit/issues/215)) ([c8f6343](https://github.com/andymai/brepkit/commit/c8f634375fd57b46f098bbb6467f9aed9bfdb44a))

## [1.3.2](https://github.com/andymai/brepkit/compare/v1.3.1...v1.3.2) (2026-03-14)


### Bug Fixes

* **math:** scale-relative Mat4 inverse singularity threshold ([#210](https://github.com/andymai/brepkit/issues/210)) ([ae66729](https://github.com/andymai/brepkit/commit/ae66729eb09e81e5c6ccd8dca0a03939fec58a65))

## [1.3.1](https://github.com/andymai/brepkit/compare/v1.3.0...v1.3.1) (2026-03-14)


### Bug Fixes

* **math:** harden Newton solvers near surface singularities (poles, apex) ([#206](https://github.com/andymai/brepkit/issues/206)) ([cd6d1bb](https://github.com/andymai/brepkit/commit/cd6d1bb2a1f49e1cfdfb7c9721048f07b66045a7))

## [1.3.0](https://github.com/andymai/brepkit/compare/v1.2.0...v1.3.0) (2026-03-13)


### Features

* **operations:** fillet radius validation against analytic face curvature ([#24](https://github.com/andymai/brepkit/issues/24)) ([#203](https://github.com/andymai/brepkit/issues/203)) ([ce0bf5a](https://github.com/andymai/brepkit/commit/ce0bf5ad27605aab79955cc1a7f6786249e46d66))


### Bug Fixes

* **operations:** robustness sprint — concave booleans, analytic area, vertex merge, healing ([#202](https://github.com/andymai/brepkit/issues/202)) ([ac5976b](https://github.com/andymai/brepkit/commit/ac5976b5b417a3d500c933988852f9e58b04fac1))

## [1.2.0](https://github.com/andymai/brepkit/compare/v1.1.0...v1.2.0) (2026-03-13)


### Features

* analytic ray-surface classify (Phase 4A) ([#200](https://github.com/andymai/brepkit/issues/200)) ([2f82ada](https://github.com/andymai/brepkit/commit/2f82ada334a0600380db5f87c080afbee1a523d8))
* **wasm:** add liftCurve2dToPlane binding ([#197](https://github.com/andymai/brepkit/issues/197)) ([7f2320c](https://github.com/andymai/brepkit/commit/7f2320c4ae3ad20aa83a616e2bf675060f9bc493))

## [1.1.0](https://github.com/andymai/brepkit/compare/v1.0.9...v1.1.0) (2026-03-13)


### Features

* **wasm:** add makeTangentArc3d binding ([#198](https://github.com/andymai/brepkit/issues/198)) ([766f54e](https://github.com/andymai/brepkit/commit/766f54e86e8ba3a23e97f96edb33e686c58c6c0a))


### Bug Fixes

* shell bbox expansion + analytic volume for boolean parity ([#196](https://github.com/andymai/brepkit/issues/196)) ([65a358a](https://github.com/andymai/brepkit/commit/65a358a2f1642107fdc71ed71daf83fcb412b1e1))

## [1.0.9](https://github.com/andymai/brepkit/compare/v1.0.8...v1.0.9) (2026-03-13)


### Performance

* AABB pre-filter + analytic classifier early exit (2.3x fuse) ([#181](https://github.com/andymai/brepkit/issues/181)) ([67b0105](https://github.com/andymai/brepkit/commit/67b010560d50c27a57be7edba9d357ef9183ff97))

## [1.0.8](https://github.com/andymai/brepkit/compare/v1.0.7...v1.0.8) (2026-03-12)


### Bug Fixes

* shell operation improvements, cylinder AABB, tessellation, and volume accuracy ([#188](https://github.com/andymai/brepkit/issues/188)) ([d19d224](https://github.com/andymai/brepkit/commit/d19d2248dbdc83af2967d40ea2e0cf2dbcd4f811))

## [1.0.7](https://github.com/andymai/brepkit/compare/v1.0.6...v1.0.7) (2026-03-11)


### Bug Fixes

* handle CW-wound profiles in extrude, sweep, pipe, revolve ([#184](https://github.com/andymai/brepkit/issues/184)) ([ee1f5d6](https://github.com/andymai/brepkit/commit/ee1f5d6f9ad44f07164a2fb2807cd620f3df6dd3))

## [1.0.6](https://github.com/andymai/brepkit/compare/v1.0.5...v1.0.6) (2026-03-11)


### Bug Fixes

* loft winding detection + wireframe edge filtering ([#182](https://github.com/andymai/brepkit/issues/182)) ([5507f55](https://github.com/andymai/brepkit/commit/5507f55012ce833d404af0b327491cbebdefd298))


### Performance

* 10x faster tessellation for cylinder/cone faces ([#180](https://github.com/andymai/brepkit/issues/180)) ([3e9b792](https://github.com/andymai/brepkit/commit/3e9b79252cdc15aa7fb2c8c906ba1844c6bf5d63))

## [1.0.5](https://github.com/andymai/brepkit/compare/v1.0.4...v1.0.5) (2026-03-11)


### Performance

* BVH buffer reuse, HashMap pre-sizing, shared-boundary fuse ([#176](https://github.com/andymai/brepkit/issues/176)) ([648d3da](https://github.com/andymai/brepkit/commit/648d3da6d6726742237bd02e8ea4597568061fa8))
* CDT batch split_face for compound_cut (10-50x honeycomb) ([#177](https://github.com/andymai/brepkit/issues/177)) ([cd24361](https://github.com/andymai/brepkit/commit/cd2436124fddafac45233a43e7a876ad1194fade))
* hash grid + precomputed positions in refine_boundary_edges ([#178](https://github.com/andymai/brepkit/issues/178)) ([56da834](https://github.com/andymai/brepkit/commit/56da834bd0cf6f3c9cf7ed6dc93cc80cdb152440))

## [1.0.4](https://github.com/andymai/brepkit/compare/v1.0.3...v1.0.4) (2026-03-11)


### Performance

* compound_cut raycast + ConvexPolyhedron classifier (8.4x honeycomb) ([#174](https://github.com/andymai/brepkit/issues/174)) ([bab38dd](https://github.com/andymai/brepkit/commit/bab38dd560cef5e889c0f469abcb25f0d181fe30))

## [1.0.3](https://github.com/andymai/brepkit/compare/v1.0.2...v1.0.3) (2026-03-11)


### Performance

* reduce cylinder/cone tessellation by 10-160x ([#172](https://github.com/andymai/brepkit/issues/172)) ([0278b02](https://github.com/andymai/brepkit/commit/0278b028471045c02974bbdc297b36efceacb799))

## [1.0.2](https://github.com/andymai/brepkit/compare/v1.0.1...v1.0.2) (2026-03-11)


### Performance

* AABB spatial filtering + compound_cut for batch boolean operations ([#170](https://github.com/andymai/brepkit/issues/170)) ([88bbdd6](https://github.com/andymai/brepkit/commit/88bbdd605d97da405e6dbba1dbbe88379ac615b0))

## [1.0.1](https://github.com/andymai/brepkit/compare/v1.0.0...v1.0.1) (2026-03-11)


### Performance

* AABB spatial filtering + compound_cut for batch boolean operations ([#168](https://github.com/andymai/brepkit/issues/168)) ([f4fe924](https://github.com/andymai/brepkit/commit/f4fe924f0c0628b6f5dad9db7977fe0df3b2afd7))
* boolean engine optimizations - inline AABB, pre-allocate, reduce curve samples ([#167](https://github.com/andymai/brepkit/issues/167)) ([526ccb7](https://github.com/andymai/brepkit/commit/526ccb7bc2aa0ec8a94fc1ee8c8ddc64cceb8e69))

## [1.0.0](https://github.com/andymai/brepkit/compare/v0.11.0...v1.0.0) (2026-03-10)


### ⚠ BREAKING CHANGES

* **operations:** makeBox now extends from (0,0,0) to (dx,dy,dz) instead of being centered at origin (-dx/2 to +dx/2).

### Features

* add checkpoint/restore for topology snapshots ([#153](https://github.com/andymai/brepkit/issues/153)) ([3fab83d](https://github.com/andymai/brepkit/commit/3fab83d607a5330cbbca6d69bcdd807cca6ed550))
* add Phase 1 foundation for OCCT feature parity ([41aca1d](https://github.com/andymai/brepkit/commit/41aca1df884e4940ab1b64cbfc20dc7142a1f69f))
* add production GCS (Geometric Constraint Solver) ([#154](https://github.com/andymai/brepkit/issues/154)) ([9a48cb9](https://github.com/andymai/brepkit/commit/9a48cb943c460e8a6c65debc7cfc4dd9c483a8d4))
* add relative tolerance for scale-aware comparisons ([#122](https://github.com/andymai/brepkit/issues/122)) ([6c748cc](https://github.com/andymai/brepkit/commit/6c748cc48cab5a3542793c24c97afb7a59b31e38))
* analytic sphere boolean with O(1) classification ([#89](https://github.com/andymai/brepkit/issues/89)) ([327d0f2](https://github.com/andymai/brepkit/commit/327d0f25227e6464ff086be236d1e253feb71d8a))
* **bench:** add unified brepkit vs OCCT benchmark comparison ([fc436ac](https://github.com/andymai/brepkit/commit/fc436acf85578059db61ffdbeec30efc89313fa6))
* **boolean:** enable analytic-analytic surface intersection in booleans ([#28](https://github.com/andymai/brepkit/issues/28)) ([c320111](https://github.com/andymai/brepkit/commit/c3201112d486e7c5d2d9b3567c05fe3fa4cbb27f))
* **boolean:** mixed-surface solid assembly (FaceSpec + assemble_solid_mixed) ([#19](https://github.com/andymai/brepkit/issues/19)) ([405236f](https://github.com/andymai/brepkit/commit/405236f2e119437c7ad1eef235d8259eb462ea48))
* **boolean:** P2.1 boolean reliability campaign ([#42](https://github.com/andymai/brepkit/issues/42)) ([6f6afb8](https://github.com/andymai/brepkit/commit/6f6afb81c75f0c565666c7aa0401e4d7fc3cda31))
* **chamfer,draft:** support solids with non-planar faces ([#24](https://github.com/andymai/brepkit/issues/24)) ([24e5bf1](https://github.com/andymai/brepkit/commit/24e5bf1f42f47168f372aba0b4b463756dcc94a2))
* cylinder-cylinder SSI + STEP reader for analytic surfaces ([#29](https://github.com/andymai/brepkit/issues/29)) ([f9e72d8](https://github.com/andymai/brepkit/commit/f9e72d81700edfdc52d79132411f750956097126))
* **cylinder:** STEP export, face-bounded tessellation, point projection ([#25](https://github.com/andymai/brepkit/issues/25)) ([7e55274](https://github.com/andymai/brepkit/commit/7e55274e1df95e0ff9b6ad5c77a4155ba1e61202))
* **extrude:** propagate inner wires (holes) through extrusion ([16e9fa5](https://github.com/andymai/brepkit/commit/16e9fa5ca49385787f5c199241c81796a1e60575))
* **extrude:** propagate inner wires through extrusion ([f456f55](https://github.com/andymai/brepkit/commit/f456f550da8cdc901e9f6f774067c9c6ca46e6b1))
* **extrude:** support NURBS profile faces with exact surface translation ([#18](https://github.com/andymai/brepkit/issues/18)) ([6f9afe0](https://github.com/andymai/brepkit/commit/6f9afe0d0ba8981d73b5dcdf8eed72f45b76f011))
* **fillet:** add vertex blend patches at 3-edge corners ([#43](https://github.com/andymai/brepkit/issues/43)) ([02abf23](https://github.com/andymai/brepkit/commit/02abf23240f41c253c94826c194e330171911bb1))
* **fillet:** rolling-ball fillet with G1-continuous NURBS blend surfaces ([#11](https://github.com/andymai/brepkit/issues/11)) ([098966c](https://github.com/andymai/brepkit/commit/098966cd868d203b1131ea33897da9c198339e70))
* **fillet:** true variable-radius canal surface generation ([#30](https://github.com/andymai/brepkit/issues/30)) ([77ed278](https://github.com/andymai/brepkit/commit/77ed278daa6783c540a121e3e632d5849befec9a))
* **heal,validate:** P2.4 healing & validation hardening ([#44](https://github.com/andymai/brepkit/issues/44)) ([72a9dbd](https://github.com/andymai/brepkit/commit/72a9dbd1078fe3b205fc234edf8c3299e543248b))
* **heal:** comprehensive shape healing with wire gap closure and face cleanup ([#12](https://github.com/andymai/brepkit/issues/12)) ([a1b8e01](https://github.com/andymai/brepkit/commit/a1b8e01a63de1104be7c9980fce326828051e9ba))
* implement Phase 1 roadmap items (P1.1, P1.3, P1.4, P1.6) ([#40](https://github.com/andymai/brepkit/issues/40)) ([4d14169](https://github.com/andymai/brepkit/commit/4d14169a05db7e70d886d0d05ea8e3195906d0a5))
* initialize brepkit workspace ([e516477](https://github.com/andymai/brepkit/commit/e516477b9823748262e681c4679cbc72a9b2ff73))
* **io,wasm:** add STL mesh import and WASM bindings for IO ([347fb69](https://github.com/andymai/brepkit/commit/347fb6901aa49dbfcef7de2b77552367eacc6ca5))
* **io,wasm:** implement 3MF export with tessellation pipeline ([0557961](https://github.com/andymai/brepkit/commit/0557961288ee4451e813c7b5a139e612311ed826))
* **io:** add glTF 2.0 binary (.glb) writer ([e292970](https://github.com/andymai/brepkit/commit/e292970411a5c095f21138065121d4870aa4e501))
* **io:** add glTF binary (.glb) reader ([e1c029e](https://github.com/andymai/brepkit/commit/e1c029ec717b430bbbaf0d757dfa51e3740c87ed))
* **io:** add IGES reader for B-Rep geometry import ([d6de44e](https://github.com/andymai/brepkit/commit/d6de44e9f49a222600abd45ceaafbee922589540))
* **io:** add IGES writer for B-Rep geometry export ([34d86c2](https://github.com/andymai/brepkit/commit/34d86c2594cdc8a40e36a36d897c087a5282e862))
* **io:** add OBJ (Wavefront) reader and writer ([f944629](https://github.com/andymai/brepkit/commit/f944629745d5a47ba81b8d773163374c22ebca9c))
* **io:** add PLY reader and writer (ASCII + binary) ([4c96f6a](https://github.com/andymai/brepkit/commit/4c96f6aa85a92e97a608badc1291bc4b858e9bfa))
* **io:** add STL export support (binary and ASCII) ([194324e](https://github.com/andymai/brepkit/commit/194324e859511408d543750ccf4423f7e43b2145))
* **io:** implement STEP reader (AP203 basic) ([1ffbe31](https://github.com/andymai/brepkit/commit/1ffbe31fccfc96e4993062f394a49201f55a4247))
* **io:** implement STL reader, 3MF reader, and STEP writer ([d4e3834](https://github.com/andymai/brepkit/commit/d4e3834449eb96c10671675c9995fd7777e176f0))
* **io:** STEP NURBS import + edge curve dispatch + adaptive analytic SSI ([c7c4fd5](https://github.com/andymai/brepkit/commit/c7c4fd5aa017c249d4a2c62713f868ba80c94e2e))
* **io:** STEP reader for NURBS surfaces, curves + edge geometry dispatch ([b3f90b8](https://github.com/andymai/brepkit/commit/b3f90b8c1803ebe9def7784f121e7a4b9074e825))
* **loft:** smooth NURBS surface loft through multiple profiles ([#14](https://github.com/andymai/brepkit/issues/14)) ([c698b82](https://github.com/andymai/brepkit/commit/c698b82d127e9a70c6777a65e872cdc91fc5e2c5))
* **math:** add analytic curve types (Line3D, Circle3D, Ellipse3D) ([804ecdf](https://github.com/andymai/brepkit/commit/804ecdf2efcb88fae528d714b9e11526a2261951))
* **math:** add NURBS curve arc length, curvature, and domain queries ([d687085](https://github.com/andymai/brepkit/commit/d687085e930d206f4d34c5f5842e4c1d1538df95))
* **math:** add NURBS curve fitting (interpolation and approximation) ([9ea6eb7](https://github.com/andymai/brepkit/commit/9ea6eb7ed69b2c00519652fdeaaebd904a115b29))
* **math:** add NURBS surface fitting from point grid ([2013f37](https://github.com/andymai/brepkit/commit/2013f37adcaef0e7e2accf538cf4bcb11a17d014))
* **math:** add NURBS-NURBS surface intersection ([dc9129a](https://github.com/andymai/brepkit/commit/dc9129aebe2632e7d940bd68b75d22b2f4b551f1))
* **math:** add point projection onto NURBS curves and surfaces ([5d32edb](https://github.com/andymai/brepkit/commit/5d32edbb495cfdd61560c303e68689a295ab7255))
* **math:** add surface-surface and line-surface intersection ([4abc4ff](https://github.com/andymai/brepkit/commit/4abc4ff7e1142465ca30226ca25dfe1944427c69))
* **math:** analytical cone/torus point projection + remove grid search fallback ([f520654](https://github.com/andymai/brepkit/commit/f5206549101a3aae42bc7b5c7b51994c35845d3b))
* **math:** analytical cone/torus projection, ~1000x faster SSI marching ([4686b52](https://github.com/andymai/brepkit/commit/4686b5266bc48e350a93a8602ab0c8930f4206ce))
* **math:** implement full brepkit-math foundation ([7accbc4](https://github.com/andymai/brepkit/commit/7accbc477c71cce0f75a77f8a94cf136e60cbe4e))
* **math:** second-order curvature analysis for SSI tangential intersections ([#21](https://github.com/andymai/brepkit/issues/21)) ([b7b7a7a](https://github.com/andymai/brepkit/commit/b7b7a7a655097493d2bd3e9bb94fcc501f519465))
* **nurbs_boolean:** CDT-based face splitting replaces polygon clipping ([#31](https://github.com/andymai/brepkit/issues/31)) ([5f8c937](https://github.com/andymai/brepkit/commit/5f8c937b01c9fa7bd4623ec772692ae394f19dda))
* **nurbs_boolean:** correct CDT region extraction + adaptive SSI marching ([a9517d2](https://github.com/andymai/brepkit/commit/a9517d251895a12f5999328ddfd41ed12aa6fa3d))
* **nurbs_boolean:** correct CDT region extraction + adaptive SSI marching ([d8cbc89](https://github.com/andymai/brepkit/commit/d8cbc891bc1f0568781798e5fe52e0c6c4a7481e))
* **offset_face:** exact analytic surface offset for Cylinder/Cone/Sphere/Torus ([#17](https://github.com/andymai/brepkit/issues/17)) ([28c9044](https://github.com/andymai/brepkit/commit/28c9044c436b8346eb0d9fe8f938d47ff59649f3))
* **offset:** proper 3-plane intersection offset with volume validation ([#16](https://github.com/andymai/brepkit/issues/16)) ([aa77d3a](https://github.com/andymai/brepkit/commit/aa77d3a3bb25251d2426f95aba828e4b15013b64))
* **operations,wasm:** add edge/wire/face length measurement ([f858e83](https://github.com/andymai/brepkit/commit/f858e8336a13a8a25984cde9200eda3c0f540c84))
* **operations,wasm:** implement chamfer and expose boolean bindings ([469e437](https://github.com/andymai/brepkit/commit/469e4371e4793359c7cfffc082cc7d3e21c64b3b))
* **operations,wasm:** implement revolve operation with NURBS tessellation ([a34bb1c](https://github.com/andymai/brepkit/commit/a34bb1c5ffc1776207390a505132f03b03c87d67))
* **operations,wasm:** implement sweep operation along NURBS paths ([f5c9417](https://github.com/andymai/brepkit/commit/f5c9417fec5a94006cdd340b25ebe8b2659d4642))
* **operations:** add 2D constraint solver for sketch mode ([2212d55](https://github.com/andymai/brepkit/commit/2212d554522a65731584280d63b36e9875fcb76f))
* **operations:** add advanced pipe sweep with scaling and contact modes ([0bef92e](https://github.com/andymai/brepkit/commit/0bef92ea037a97ec1def9a65f19cb338f44587e5))
* **operations:** add assembly management with positioned components ([969fc83](https://github.com/andymai/brepkit/commit/969fc832f10600554433a4c2acaa0c695197096a))
* **operations:** add compound operations (explode, fuse_all, bbox) ([04558ec](https://github.com/andymai/brepkit/commit/04558ec0a7e4c25b7466760f8565ebd2d5d901b7))
* **operations:** add defeaturing (feature removal for simulation) ([7120d34](https://github.com/andymai/brepkit/commit/7120d342c5dcd19f7a86c082f91aa5ae33458f74))
* **operations:** add distance measurement (point-to-solid, solid-to-solid) ([ac8af03](https://github.com/andymai/brepkit/commit/ac8af033d302ad0e8cc93c91bcf4dec17874d619))
* **operations:** add draft angle operation for mold taper ([f35759a](https://github.com/andymai/brepkit/commit/f35759a19b66e920241d9bbea40e2de33dd9bdb7))
* **operations:** add evolution tracking for boolean operations ([#4](https://github.com/andymai/brepkit/issues/4)) ([3c2ced9](https://github.com/andymai/brepkit/commit/3c2ced9e59ebc80bff4e275b28e159041a66d7e3))
* **operations:** add exact NURBS boolean foundation with SSI + pcurves ([719a966](https://github.com/andymai/brepkit/commit/719a9669fcae9949dbd280e1051b5c24459f401b))
* **operations:** add face offset operation; update IO module exports ([8e4c26c](https://github.com/andymai/brepkit/commit/8e4c26cd85f0cc1e404fc3176583fdd25475d9c7))
* **operations:** add face thicken; fix review issues ([1fc7f52](https://github.com/andymai/brepkit/commit/1fc7f5295bc539587c9385d52f5fee04fe7dc115))
* **operations:** add feature recognition for B-Rep solids ([4a7dc2f](https://github.com/andymai/brepkit/commit/4a7dc2fb70c126e3a7a9223e9f7758d470b38320))
* **operations:** add helical sweep for thread/spring geometry ([258e5dd](https://github.com/andymai/brepkit/commit/258e5dd23bb71b031706053fa017f06e565e55a1))
* **operations:** add linear and circular pattern operations ([c8c5e0c](https://github.com/andymai/brepkit/commit/c8c5e0c96a4f9eca74b8308f15e3b5730d70a95a))
* **operations:** add pipe sweep with optional scaling guide ([273efed](https://github.com/andymai/brepkit/commit/273efed9109dae555f287e8c012522dcd1f12bf7))
* **operations:** add point-in-solid classification ([ef08826](https://github.com/andymai/brepkit/commit/ef08826ff83f9e69d026894cdf8d4cfe0a470a4b))
* **operations:** add primitives, section, and loft operations ([28a5918](https://github.com/andymai/brepkit/commit/28a591873dd69267b2e1dcf0472326411d1cb7f1))
* **operations:** add solid copy and mirror operations ([5164c1b](https://github.com/andymai/brepkit/commit/5164c1b862bfbc7c3a80e0dcf9d0838355e3c452))
* **operations:** add solid offset and Coons patch face filling ([5180f7e](https://github.com/andymai/brepkit/commit/5180f7e0b1e31a399e903d040bd04120cdee137c))
* **operations:** add solid split operation (cut by plane) ([31ece14](https://github.com/andymai/brepkit/commit/31ece1491122ca186a2149ca05c2b93844b3de7b))
* **operations:** add solid validation and vertex healing ([ab0c5ca](https://github.com/andymai/brepkit/commit/ab0c5cab192affddb9bab444fd12c89598bb8e9e))
* **operations:** add topology sewing (merge loose faces into shells) ([ae2e178](https://github.com/andymai/brepkit/commit/ae2e178dc06758dc1e908159a5f3c547316ce36c))
* **operations:** add variable-radius fillet with radius laws ([3a723ce](https://github.com/andymai/brepkit/commit/3a723ce4676c01f21bf777c0c1e7423c5c559c1d))
* **operations:** add wire offset (2D parallel curves) ([1875c1b](https://github.com/andymai/brepkit/commit/1875c1b79de4db6c6c926861c66b5e6d56c312cb))
* **operations:** enable boolean operations on NURBS solids ([fff5e09](https://github.com/andymai/brepkit/commit/fff5e09e477678e075a812f46e17cfc95481f21f))
* **operations:** exact analytic booleans preserving surface types ([e9e4a40](https://github.com/andymai/brepkit/commit/e9e4a40eeabb5f997455079212b186d61fe42705))
* **operations:** exact analytic booleans preserving surface types ([b110646](https://github.com/andymai/brepkit/commit/b11064666fcdf2fbc81aecdb2e563d27de1acafe))
* **operations:** expand shape healing pipeline ([443b7c9](https://github.com/andymai/brepkit/commit/443b7c93960f4b75ae9f44311c5ab806c7c0b133))
* **operations:** extend section operation to support NURBS faces ([091154f](https://github.com/andymai/brepkit/commit/091154f31aae1595702d431578279c96f1bc9f7f))
* **operations:** implement boolean operations for planar faces ([12371bc](https://github.com/andymai/brepkit/commit/12371bc2a5189ed5129e1842cf022620aaf87a94))
* **operations:** implement NURBS face splitting along trim curves ([d5ac8cd](https://github.com/andymai/brepkit/commit/d5ac8cd4e6b934c8f45f2cbebdc023ee00afaa89))
* **operations:** implement shell/offset and real fillet operations ([68e41fc](https://github.com/andymai/brepkit/commit/68e41fc6cc6f36c646ded2aa16e2afe9705c4163))
* **operations:** place makeBox corner at origin for OCCT compat ([#2](https://github.com/andymai/brepkit/issues/2)) ([da6e5c1](https://github.com/andymai/brepkit/commit/da6e5c1850fb7c516f741722aa0cc6f45a0b4b72))
* **operations:** replace fan triangulation with ear-clipping ([d122657](https://github.com/andymai/brepkit/commit/d122657f7af9972b4c7fe909aac8d2659d9fd9f3))
* **operations:** support closed-path sweep ([#68](https://github.com/andymai/brepkit/issues/68)) ([b965c60](https://github.com/andymai/brepkit/commit/b965c60f72135df4ff0ce6e76b270e83f52a8549))
* performance optimizations — packed mesh transfer, fused copy+transform, analytic boolean fast path ([fd1ff7b](https://github.com/andymai/brepkit/commit/fd1ff7b554e1f48da0d97ea486630bbdb7fafe4f))
* **primitives:** share topological edges between lateral and cap faces ([#10](https://github.com/andymai/brepkit/issues/10)) ([0028667](https://github.com/andymai/brepkit/commit/002866752a621e957215ba4ea8cfd6041ec50e58))
* **revolve,tessellate:** inner wire propagation + curvature-adaptive analytic tessellation ([13de843](https://github.com/andymai/brepkit/commit/13de8434098edc2609cc99b92abc9f1068392b99))
* **revolve,tessellate:** inner wire propagation + curvature-adaptive tessellation ([806c4ad](https://github.com/andymai/brepkit/commit/806c4addeb407625e27d0271c6a9d0e94db826f7))
* **shell_op:** support non-planar faces via offset_face + FaceSpec ([#22](https://github.com/andymai/brepkit/issues/22)) ([bf5eb6f](https://github.com/andymai/brepkit/commit/bf5eb6f2dab6f686d7924799ecff0ab9d832aa5e))
* **split:** preserve non-planar faces when splitting solids ([#23](https://github.com/andymai/brepkit/issues/23)) ([4a30fc0](https://github.com/andymai/brepkit/commit/4a30fc09fc3d1ff2fd476db65b31266e9d424610))
* **sweep,pipe:** propagate inner wires through all sweep variants ([2bffed0](https://github.com/andymai/brepkit/commit/2bffed0eeef26ad2a4eb04eb947ff5dd68f5c99c))
* **sweep,pipe:** propagate inner wires through all sweep variants ([2df9cea](https://github.com/andymai/brepkit/commit/2df9cea82c67e3696fc036fb64c36b6babaec039))
* **sweep,wasm:** smooth NURBS sweep + WASM bindings for loftSmooth/sweepSmooth ([#15](https://github.com/andymai/brepkit/issues/15)) ([9741de3](https://github.com/andymai/brepkit/commit/9741de3023b12c1a5075fc373aa0672e4f50d8a6))
* **tessellate:** curvature-adaptive NURBS subdivision with sag + edge metrics ([#13](https://github.com/andymai/brepkit/issues/13)) ([b6fe516](https://github.com/andymai/brepkit/commit/b6fe516136d5d2e435bb8ffe954bdaf02579199f))
* **tessellate:** watertight solid tessellation with shared edge vertices ([#9](https://github.com/andymai/brepkit/issues/9)) ([25e2a17](https://github.com/andymai/brepkit/commit/25e2a176978b0f3fc8c50c6713b39a18ad244859))
* **thicken:** support NURBS and analytic surface faces ([#20](https://github.com/andymai/brepkit/issues/20)) ([56a4c07](https://github.com/andymai/brepkit/commit/56a4c0743d171e684695850f31547119efc6a639))
* **topology,operations:** add Topology context and implement first operations ([b60818d](https://github.com/andymai/brepkit/commit/b60818df95e77d3ea67d6f7a0a16fe2b9059c7df))
* **topology:** add builder utilities for edges, wires, and faces ([d7fc297](https://github.com/andymai/brepkit/commit/d7fc297123cb067a8ef467fc1ed68367291bb353))
* **topology:** add CompSolid entity type ([f8c8847](https://github.com/andymai/brepkit/commit/f8c88476e7f9d19a9def0326ce3845bdd26ce16d))
* **topology:** add explorer/query API; fix section threshold bug ([e0d145d](https://github.com/andymai/brepkit/commit/e0d145daabfe9fc290a5da0180e2542da198e226))
* **wasm:** add BrepKernel WASM bindings for JS API ([b399c02](https://github.com/andymai/brepkit/commit/b399c027662b02c05751abb870b4d95df917e3c1))
* **wasm:** add distance, sewing WASM bindings ([4f6ba5f](https://github.com/andymai/brepkit/commit/4f6ba5f471977fa113edfed3a393541d756e9a41))
* **wasm:** add semantic APIs for shape orientation and reversal ([#5](https://github.com/andymai/brepkit/issues/5)) ([d6561da](https://github.com/andymai/brepkit/commit/d6561dad4c6c95fc2db136f2815fba0379a30895))
* **wasm:** add split, draft, and pipe WASM bindings ([7a36e1b](https://github.com/andymai/brepkit/commit/7a36e1b986c5675ca3d3666d07c66b311fb40341))
* **wasm:** add STL export, copy, mirror, and pattern bindings ([7c1e43d](https://github.com/andymai/brepkit/commit/7c1e43df4bdaeb38d997f7ab9ef6dbe6fdb88442))
* **wasm:** add topology query bindings; fix review issues ([d05f03e](https://github.com/andymai/brepkit/commit/d05f03e3bb66bc7397784b01391a1b76eaa0fcdd))
* **wasm:** expose primitives, section, loft, shell, chamfer, fillet bindings ([51101f5](https://github.com/andymai/brepkit/commit/51101f5b2330055e314ac76dee4a940562659b2f))
* **wasm:** feature-gate IO for core-only bundle under 400KB ([#46](https://github.com/andymai/brepkit/issues/46)) ([b3d72eb](https://github.com/andymai/brepkit/commit/b3d72ebda3fb0ab7cd47e45fbefa394b57f6f76e))
* **wasm:** topology traversal exports for compounds, shells, wires ([#1](https://github.com/andymai/brepkit/issues/1)) ([ed38d5d](https://github.com/andymai/brepkit/commit/ed38d5d1955fd936c9cded9f03cc7596461fa4b5))
* xtask WASM build pipeline with validation and smoke test ([#81](https://github.com/andymai/brepkit/issues/81)) ([9595615](https://github.com/andymai/brepkit/commit/95956155fd14f3200c9b230a9fa2ef7bbe970ba6))


### Bug Fixes

* add Cone classifier and fix false coplanar detection ([#140](https://github.com/andymai/brepkit/issues/140)) ([4755334](https://github.com/andymai/brepkit/commit/4755334c2c1d77295fc70a24ded545130e5e1de0))
* add Newton correction to SSI marching method ([#143](https://github.com/andymai/brepkit/issues/143)) ([4cd18bf](https://github.com/andymai/brepkit/commit/4cd18bf71cf642a8aacb6a5c812c8555630bde56))
* address 110 brepjs-wasm test failures across 12 categories ([#74](https://github.com/andymai/brepkit/issues/74)) ([df31ae4](https://github.com/andymai/brepkit/commit/df31ae4f6c1ef4e3346a24804836bc463345ce9d))
* address code review issues; add WASM bindings for IGES/helix ([2be8ba0](https://github.com/andymai/brepkit/commit/2be8ba0932123b841946f034ebb74fa879eff5a5))
* address outstanding PR review comments ([#94](https://github.com/andymai/brepkit/issues/94)) ([483d990](https://github.com/andymai/brepkit/commit/483d990537c5be9ec0c0138976538c5731f1ba47))
* architecture improvements — curved fillets, NURBS boolean, SoS predicates ([#114](https://github.com/andymai/brepkit/issues/114)) ([5fdcd58](https://github.com/andymai/brepkit/commit/5fdcd58be0f1809fcb2d54430fc3aae7bb073927))
* boolean robustness — multi-ray classification, coplanar handling, exact predicates ([#108](https://github.com/andymai/brepkit/issues/108)) ([82d45c8](https://github.com/andymai/brepkit/commit/82d45c81773cd0a0b232713a83c4fc111a595f31))
* brepjs compatibility fixes across geometry and operations ([#76](https://github.com/andymai/brepkit/issues/76)) ([f17f392](https://github.com/andymai/brepkit/commit/f17f3929b7182ad2a4d689c6b815d9e6225aecf2))
* **ci:** update deny.toml for cargo-deny v0.19 ([682b89f](https://github.com/andymai/brepkit/commit/682b89f50685db04090576eda00745f4219c3080))
* **ci:** use GitHub App token for release-please ([#58](https://github.com/andymai/brepkit/issues/58)) ([462d6c4](https://github.com/andymai/brepkit/commit/462d6c434721f5e4fe8150112a1d00f2e6e53d5f))
* compound extrude winding + relaxed validation for brepjs compat ([#160](https://github.com/andymai/brepkit/issues/160)) ([bfe8f91](https://github.com/andymai/brepkit/commit/bfe8f9170500d7bae84755ff88e30c73279551c4))
* compute cylinder band normal from surface point, not centroid ([#92](https://github.com/andymai/brepkit/issues/92)) ([24f52ee](https://github.com/andymai/brepkit/commit/24f52ee6703582fda742c00825d7f4ec621b48a1))
* cone classifier uses vertex radii instead of wrong apex ([c010dc3](https://github.com/andymai/brepkit/commit/c010dc3b59a42e23c1ded90ae825a5bf981664dc))
* cone nappe direction and cylinder-box test geometry ([#137](https://github.com/andymai/brepkit/issues/137)) ([7fbf774](https://github.com/andymai/brepkit/commit/7fbf774f03139dfc6fb9bb7834953f4b820234f6))
* cone parameterization, STEP face orientation, angular range ([#148](https://github.com/andymai/brepkit/issues/148)) ([1ddfed3](https://github.com/andymai/brepkit/commit/1ddfed331aad8ba5cd8e7ec9970df20275133c81))
* consolidate boolean edges and prevent fillet panic corruption ([#106](https://github.com/andymai/brepkit/issues/106)) ([7c5588a](https://github.com/andymai/brepkit/commit/7c5588a2660d938ca4a347c3114f6d146faa3f0b))
* deduplicate edges in analytic boolean for proper adjacency ([9a09ff7](https://github.com/andymai/brepkit/commit/9a09ff70bf7f94fe63c4bbb1846197c6f389b2f9))
* deep robustness — polygon clipping, Newton singularity, fat line signs, CSI ([#113](https://github.com/andymai/brepkit/issues/113)) ([2337aab](https://github.com/andymai/brepkit/commit/2337aab2e2c87e782dae02dc58f1c5632d6d8b6e))
* exclude non-code paths from release-please version bumps ([#54](https://github.com/andymai/brepkit/issues/54)) ([bac08ce](https://github.com/andymai/brepkit/commit/bac08ce3a9076ccf98a7a3ec2a0f97c2036a8970))
* fillet robustness — edge curves, rational arcs, validation, spherical blends ([#112](https://github.com/andymai/brepkit/issues/112)) ([d69391e](https://github.com/andymai/brepkit/commit/d69391efa5804c0a1fbfec7c8f344b9fc790facb))
* fillet tolerates non-manifold edges from boolean results ([#96](https://github.com/andymai/brepkit/issues/96)) ([b64caa8](https://github.com/andymai/brepkit/commit/b64caa81b93e023a3121f59a10682c6fef73ca78))
* fillet/chamfer side-face corner trimming produces closed shells ([#132](https://github.com/andymai/brepkit/issues/132)) ([14f060d](https://github.com/andymai/brepkit/commit/14f060dd4a3e1fd42a0c04c54da4d8817fa5742b))
* harden operation tests with volume/area assertions and fix extrude inner-wall normals ([#150](https://github.com/andymai/brepkit/issues/150)) ([c6b54b5](https://github.com/andymai/brepkit/commit/c6b54b553c257c595d651d175a407f316934b078))
* **measure:** analytic volume for sphere, cylinder, cone, torus ([#62](https://github.com/andymai/brepkit/issues/62)) ([368ec48](https://github.com/andymai/brepkit/commit/368ec4873c09285e6973d0070482781275533127))
* NURBS intersection foundation — periodic surfaces, 4D Newton, overlap detection ([#109](https://github.com/andymai/brepkit/issues/109)) ([82c3b95](https://github.com/andymai/brepkit/commit/82c3b95d3e57a7193875334dd895989e1d07ccad))
* **operations:** analytic boolean for contained curves ([#65](https://github.com/andymai/brepkit/issues/65)) ([49a7568](https://github.com/andymai/brepkit/commit/49a7568236ef8e621e2aa495e29250478eaa0e8c))
* **operations:** fix intersect(box, sphere) 3400× perf regression ([#55](https://github.com/andymai/brepkit/issues/55)) ([5fd0fcc](https://github.com/andymai/brepkit/commit/5fd0fcc119be1c6f38d1e8196503799e51428bbd))
* release-please and npm publish configuration ([#52](https://github.com/andymai/brepkit/issues/52)) ([f6726f1](https://github.com/andymai/brepkit/commit/f6726f1beedbef3ab417912535aff09788146742))
* resolve boolean open-shell bugs via boundary edge refinement ([#130](https://github.com/andymai/brepkit/issues/130)) ([f7caef9](https://github.com/andymai/brepkit/commit/f7caef9bd535c4434a87e23973ed1bc279d8e913))
* sphere topology + CDT-constrained NURBS tessellation ([#50](https://github.com/andymai/brepkit/issues/50)) ([6c9b953](https://github.com/andymai/brepkit/commit/6c9b953011d73963f244403094753d3ab19c27f4))
* sphere-cylinder intersection and tangent-touch classification ([#145](https://github.com/andymai/brepkit/issues/145)) ([b00f3b7](https://github.com/andymai/brepkit/commit/b00f3b761d08edbaee918669123096b23d7fb8e2))
* split non-manifold edges after boolean assembly ([#139](https://github.com/andymai/brepkit/issues/139)) ([5e06ef2](https://github.com/andymai/brepkit/commit/5e06ef283f1b28f3cf4f6c65cc85d1dd0b1e7779))
* Sprint 8 — SSI perf, adaptive offsets, G1 fillets, algebraic SSI ([#115](https://github.com/andymai/brepkit/issues/115)) ([20b9943](https://github.com/andymai/brepkit/commit/20b99435f5735426291dbc8145af5ececd1e40f5))
* SSI branch detection and offset self-intersection trimming ([#120](https://github.com/andymai/brepkit/issues/120)) ([e287fd0](https://github.com/andymai/brepkit/commit/e287fd08eafad9da23ebf4b8e1bf47f2a0458e88))
* tessellation correctness — concave holes, analytic u_range, CDT, PCurves ([#110](https://github.com/andymai/brepkit/issues/110)) ([5ecd91e](https://github.com/andymai/brepkit/commit/5ecd91e2a22a33635abf40d1a64dc2c912866806))
* tessellation double-flip, validation false positives, torus topology ([#127](https://github.com/andymai/brepkit/issues/127)) ([4be7cff](https://github.com/andymai/brepkit/commit/4be7cff3f930044d9a444ff2a39594cb5f926fc4))
* Tier 1 critical fixes — SSI domains, STEP I/O, extrude surfaces ([#104](https://github.com/andymai/brepkit/issues/104)) ([14069fd](https://github.com/andymai/brepkit/commit/14069fdd69cff3d272c8fb68abc24dd0ffe6f911))
* use simple release type for cargo workspace compatibility ([#56](https://github.com/andymai/brepkit/issues/56)) ([3672800](https://github.com/andymai/brepkit/commit/3672800f5e9b61ee28acbc2566e241d9af31fd42))
* **validate:** support genus-1+ solids in Euler characteristic check ([ae7b51b](https://github.com/andymai/brepkit/commit/ae7b51b26820f6352427c6432b80dfd64c851d21))
* **validate:** support genus-1+ solids in Euler characteristic check ([897c312](https://github.com/andymai/brepkit/commit/897c312024b3f2fde0fd0d4cd24b61b5936b9361))
* **wasm:** align edge curve types, fix section, add wire ops ([#71](https://github.com/andymai/brepkit/issues/71)) ([3186285](https://github.com/andymai/brepkit/commit/3186285c8ec880387350894d35f248554e545371))
* **wasm:** face domain queries use actual wire bounds for cylinder/cone ([#26](https://github.com/andymai/brepkit/issues/26)) ([a9e696c](https://github.com/andymai/brepkit/commit/a9e696c137ad4589bd8866c8c8b8ea9649fbd0d4))
* **wasm:** use npm-expected repository URL format in Cargo.toml ([#51](https://github.com/andymai/brepkit/issues/51)) ([97ea812](https://github.com/andymai/brepkit/commit/97ea812893b0a0fadd6d388a04f3d6a48203eeb3))


### Performance

* algorithmic optimizations for booleans, CDT, and tessellation ([#102](https://github.com/andymai/brepkit/issues/102)) ([a7383e8](https://github.com/andymai/brepkit/commit/a7383e82b3553c989e0c4c1fef118b10d36a031c))
* fix algorithmic bottlenecks — test suite 370s → 9s ([#125](https://github.com/andymai/brepkit/issues/125)) ([27ae79f](https://github.com/andymai/brepkit/commit/27ae79f2eb9ac5bec2d36f36bdce85ecd04bc774))
* fix intersect(box,sphere) benchmark panic ([#45](https://github.com/andymai/brepkit/issues/45)) ([787e016](https://github.com/andymai/brepkit/commit/787e01627f54078134e34b7b64c70fa6a3b46da7))
* preserve analytic surfaces through sequential booleans ([#98](https://github.com/andymai/brepkit/issues/98)) ([7923932](https://github.com/andymai/brepkit/commit/7923932149a29acd58536cdd82000d35dd0c8d08))

## [0.10.1](https://github.com/andymai/brepkit/compare/v0.10.0...v0.10.1) (2026-03-10)


### Bug Fixes

* compound extrude winding + relaxed validation for brepjs compat ([#160](https://github.com/andymai/brepkit/issues/160)) ([bfe8f91](https://github.com/andymai/brepkit/commit/bfe8f9170500d7bae84755ff88e30c73279551c4))

## [0.10.0](https://github.com/andymai/brepkit/compare/v0.9.0...v0.10.0) (2026-03-10)


### Features

* add production GCS (Geometric Constraint Solver) ([#154](https://github.com/andymai/brepkit/issues/154)) ([9a48cb9](https://github.com/andymai/brepkit/commit/9a48cb943c460e8a6c65debc7cfc4dd9c483a8d4))

## [0.9.0](https://github.com/andymai/brepkit/compare/v0.8.10...v0.9.0) (2026-03-10)


### Features

* add checkpoint/restore for topology snapshots ([#153](https://github.com/andymai/brepkit/issues/153)) ([3fab83d](https://github.com/andymai/brepkit/commit/3fab83d607a5330cbbca6d69bcdd807cca6ed550))

## [0.8.10](https://github.com/andymai/brepkit/compare/v0.8.9...v0.8.10) (2026-03-10)


### Bug Fixes

* harden operation tests with volume/area assertions and fix extrude inner-wall normals ([#150](https://github.com/andymai/brepkit/issues/150)) ([c6b54b5](https://github.com/andymai/brepkit/commit/c6b54b553c257c595d651d175a407f316934b078))

## [0.8.9](https://github.com/andymai/brepkit/compare/v0.8.8...v0.8.9) (2026-03-10)


### Bug Fixes

* cone classifier uses vertex radii instead of wrong apex ([c010dc3](https://github.com/andymai/brepkit/commit/c010dc3b59a42e23c1ded90ae825a5bf981664dc))
* cone parameterization, STEP face orientation, angular range ([#148](https://github.com/andymai/brepkit/issues/148)) ([1ddfed3](https://github.com/andymai/brepkit/commit/1ddfed331aad8ba5cd8e7ec9970df20275133c81))

## [0.8.8](https://github.com/andymai/brepkit/compare/v0.8.7...v0.8.8) (2026-03-10)


### Bug Fixes

* sphere-cylinder intersection and tangent-touch classification ([#145](https://github.com/andymai/brepkit/issues/145)) ([b00f3b7](https://github.com/andymai/brepkit/commit/b00f3b761d08edbaee918669123096b23d7fb8e2))

## [0.8.7](https://github.com/andymai/brepkit/compare/v0.8.6...v0.8.7) (2026-03-10)


### Bug Fixes

* add Newton correction to SSI marching method ([#143](https://github.com/andymai/brepkit/issues/143)) ([4cd18bf](https://github.com/andymai/brepkit/commit/4cd18bf71cf642a8aacb6a5c812c8555630bde56))

## [0.8.6](https://github.com/andymai/brepkit/compare/v0.8.5...v0.8.6) (2026-03-10)


### Bug Fixes

* add Cone classifier and fix false coplanar detection ([#140](https://github.com/andymai/brepkit/issues/140)) ([4755334](https://github.com/andymai/brepkit/commit/4755334c2c1d77295fc70a24ded545130e5e1de0))
* split non-manifold edges after boolean assembly ([#139](https://github.com/andymai/brepkit/issues/139)) ([5e06ef2](https://github.com/andymai/brepkit/commit/5e06ef283f1b28f3cf4f6c65cc85d1dd0b1e7779))

## [0.8.5](https://github.com/andymai/brepkit/compare/v0.8.4...v0.8.5) (2026-03-10)


### Bug Fixes

* cone nappe direction and cylinder-box test geometry ([#137](https://github.com/andymai/brepkit/issues/137)) ([7fbf774](https://github.com/andymai/brepkit/commit/7fbf774f03139dfc6fb9bb7834953f4b820234f6))

## [0.8.4](https://github.com/andymai/brepkit/compare/v0.8.3...v0.8.4) (2026-03-10)


### Bug Fixes

* fillet/chamfer side-face corner trimming produces closed shells ([#132](https://github.com/andymai/brepkit/issues/132)) ([14f060d](https://github.com/andymai/brepkit/commit/14f060dd4a3e1fd42a0c04c54da4d8817fa5742b))

## [0.8.3](https://github.com/andymai/brepkit/compare/v0.8.2...v0.8.3) (2026-03-10)


### Bug Fixes

* resolve boolean open-shell bugs via boundary edge refinement ([#130](https://github.com/andymai/brepkit/issues/130)) ([f7caef9](https://github.com/andymai/brepkit/commit/f7caef9bd535c4434a87e23973ed1bc279d8e913))

## [0.8.2](https://github.com/andymai/brepkit/compare/v0.8.1...v0.8.2) (2026-03-10)


### Bug Fixes

* tessellation double-flip, validation false positives, torus topology ([#127](https://github.com/andymai/brepkit/issues/127)) ([4be7cff](https://github.com/andymai/brepkit/commit/4be7cff3f930044d9a444ff2a39594cb5f926fc4))

## [0.8.1](https://github.com/andymai/brepkit/compare/v0.8.0...v0.8.1) (2026-03-09)


### Performance Improvements

* fix algorithmic bottlenecks — test suite 370s → 9s ([#125](https://github.com/andymai/brepkit/issues/125)) ([27ae79f](https://github.com/andymai/brepkit/commit/27ae79f2eb9ac5bec2d36f36bdce85ecd04bc774))

## [0.8.0](https://github.com/andymai/brepkit/compare/v0.7.13...v0.8.0) (2026-03-09)


### Features

* add relative tolerance for scale-aware comparisons ([#122](https://github.com/andymai/brepkit/issues/122)) ([6c748cc](https://github.com/andymai/brepkit/commit/6c748cc48cab5a3542793c24c97afb7a59b31e38))

## [0.7.13](https://github.com/andymai/brepkit/compare/v0.7.12...v0.7.13) (2026-03-09)


### Bug Fixes

* SSI branch detection and offset self-intersection trimming ([#120](https://github.com/andymai/brepkit/issues/120)) ([e287fd0](https://github.com/andymai/brepkit/commit/e287fd08eafad9da23ebf4b8e1bf47f2a0458e88))

## [0.7.12](https://github.com/andymai/brepkit/compare/v0.7.11...v0.7.12) (2026-03-09)


### Bug Fixes

* architecture improvements — curved fillets, NURBS boolean, SoS predicates ([#114](https://github.com/andymai/brepkit/issues/114)) ([5fdcd58](https://github.com/andymai/brepkit/commit/5fdcd58be0f1809fcb2d54430fc3aae7bb073927))

## [0.7.11](https://github.com/andymai/brepkit/compare/v0.7.10...v0.7.11) (2026-03-09)


### Bug Fixes

* Sprint 8 — SSI perf, adaptive offsets, G1 fillets, algebraic SSI ([#115](https://github.com/andymai/brepkit/issues/115)) ([20b9943](https://github.com/andymai/brepkit/commit/20b99435f5735426291dbc8145af5ececd1e40f5))

## [0.7.10](https://github.com/andymai/brepkit/compare/v0.7.9...v0.7.10) (2026-03-09)


### Bug Fixes

* deep robustness — polygon clipping, Newton singularity, fat line signs, CSI ([#113](https://github.com/andymai/brepkit/issues/113)) ([2337aab](https://github.com/andymai/brepkit/commit/2337aab2e2c87e782dae02dc58f1c5632d6d8b6e))

## [0.7.9](https://github.com/andymai/brepkit/compare/v0.7.8...v0.7.9) (2026-03-09)


### Bug Fixes

* boolean robustness — multi-ray classification, coplanar handling, exact predicates ([#108](https://github.com/andymai/brepkit/issues/108)) ([82d45c8](https://github.com/andymai/brepkit/commit/82d45c81773cd0a0b232713a83c4fc111a595f31))
* fillet robustness — edge curves, rational arcs, validation, spherical blends ([#112](https://github.com/andymai/brepkit/issues/112)) ([d69391e](https://github.com/andymai/brepkit/commit/d69391efa5804c0a1fbfec7c8f344b9fc790facb))
* NURBS intersection foundation — periodic surfaces, 4D Newton, overlap detection ([#109](https://github.com/andymai/brepkit/issues/109)) ([82c3b95](https://github.com/andymai/brepkit/commit/82c3b95d3e57a7193875334dd895989e1d07ccad))
* tessellation correctness — concave holes, analytic u_range, CDT, PCurves ([#110](https://github.com/andymai/brepkit/issues/110)) ([5ecd91e](https://github.com/andymai/brepkit/commit/5ecd91e2a22a33635abf40d1a64dc2c912866806))

## [0.7.8](https://github.com/andymai/brepkit/compare/v0.7.7...v0.7.8) (2026-03-09)


### Bug Fixes

* consolidate boolean edges and prevent fillet panic corruption ([#106](https://github.com/andymai/brepkit/issues/106)) ([7c5588a](https://github.com/andymai/brepkit/commit/7c5588a2660d938ca4a347c3114f6d146faa3f0b))

## [0.7.7](https://github.com/andymai/brepkit/compare/v0.7.6...v0.7.7) (2026-03-09)


### Bug Fixes

* Tier 1 critical fixes — SSI domains, STEP I/O, extrude surfaces ([#104](https://github.com/andymai/brepkit/issues/104)) ([14069fd](https://github.com/andymai/brepkit/commit/14069fdd69cff3d272c8fb68abc24dd0ffe6f911))

## [0.7.6](https://github.com/andymai/brepkit/compare/v0.7.5...v0.7.6) (2026-03-09)


### Performance Improvements

* algorithmic optimizations for booleans, CDT, and tessellation ([#102](https://github.com/andymai/brepkit/issues/102)) ([a7383e8](https://github.com/andymai/brepkit/commit/a7383e82b3553c989e0c4c1fef118b10d36a031c))

## [0.7.5](https://github.com/andymai/brepkit/compare/v0.7.4...v0.7.5) (2026-03-09)


### Performance Improvements

* preserve analytic surfaces through sequential booleans ([#98](https://github.com/andymai/brepkit/issues/98)) ([7923932](https://github.com/andymai/brepkit/commit/7923932149a29acd58536cdd82000d35dd0c8d08))

## [0.7.4](https://github.com/andymai/brepkit/compare/v0.7.3...v0.7.4) (2026-03-08)


### Bug Fixes

* fillet tolerates non-manifold edges from boolean results ([#96](https://github.com/andymai/brepkit/issues/96)) ([b64caa8](https://github.com/andymai/brepkit/commit/b64caa81b93e023a3121f59a10682c6fef73ca78))

## [0.7.3](https://github.com/andymai/brepkit/compare/v0.7.2...v0.7.3) (2026-03-08)


### Bug Fixes

* address outstanding PR review comments ([#94](https://github.com/andymai/brepkit/issues/94)) ([483d990](https://github.com/andymai/brepkit/commit/483d990537c5be9ec0c0138976538c5731f1ba47))

## [0.7.2](https://github.com/andymai/brepkit/compare/v0.7.1...v0.7.2) (2026-03-08)


### Bug Fixes

* compute cylinder band normal from surface point, not centroid ([#92](https://github.com/andymai/brepkit/issues/92)) ([24f52ee](https://github.com/andymai/brepkit/commit/24f52ee6703582fda742c00825d7f4ec621b48a1))

## [0.7.1](https://github.com/andymai/brepkit/compare/v0.7.0...v0.7.1) (2026-03-08)


### Bug Fixes

* deduplicate edges in analytic boolean for proper adjacency ([9a09ff7](https://github.com/andymai/brepkit/commit/9a09ff70bf7f94fe63c4bbb1846197c6f389b2f9))

## [0.7.0](https://github.com/andymai/brepkit/compare/v0.6.0...v0.7.0) (2026-03-08)


### Features

* analytic sphere boolean with O(1) classification ([#89](https://github.com/andymai/brepkit/issues/89)) ([327d0f2](https://github.com/andymai/brepkit/commit/327d0f25227e6464ff086be236d1e253feb71d8a))

## [0.6.0](https://github.com/andymai/brepkit/compare/v0.5.3...v0.6.0) (2026-03-08)


### Features

* xtask WASM build pipeline with validation and smoke test ([#81](https://github.com/andymai/brepkit/issues/81)) ([9595615](https://github.com/andymai/brepkit/commit/95956155fd14f3200c9b230a9fa2ef7bbe970ba6))

## [0.5.3](https://github.com/andymai/brepkit/compare/v0.5.2...v0.5.3) (2026-03-08)


### Bug Fixes

* brepjs compatibility fixes across geometry and operations ([#76](https://github.com/andymai/brepkit/issues/76)) ([f17f392](https://github.com/andymai/brepkit/commit/f17f3929b7182ad2a4d689c6b815d9e6225aecf2))

## [0.5.2](https://github.com/andymai/brepkit/compare/v0.5.1...v0.5.2) (2026-03-06)


### Bug Fixes

* address 110 brepjs-wasm test failures across 12 categories ([#74](https://github.com/andymai/brepkit/issues/74)) ([df31ae4](https://github.com/andymai/brepkit/commit/df31ae4f6c1ef4e3346a24804836bc463345ce9d))

## [0.5.1](https://github.com/andymai/brepkit/compare/v0.5.0...v0.5.1) (2026-03-06)


### Bug Fixes

* **wasm:** align edge curve types, fix section, add wire ops ([#71](https://github.com/andymai/brepkit/issues/71)) ([3186285](https://github.com/andymai/brepkit/commit/3186285c8ec880387350894d35f248554e545371))

## [0.5.0](https://github.com/andymai/brepkit/compare/v0.4.3...v0.5.0) (2026-03-05)


### Features

* **operations:** support closed-path sweep ([#68](https://github.com/andymai/brepkit/issues/68)) ([b965c60](https://github.com/andymai/brepkit/commit/b965c60f72135df4ff0ce6e76b270e83f52a8549))

## [0.4.3](https://github.com/andymai/brepkit/compare/v0.4.2...v0.4.3) (2026-03-05)


### Bug Fixes

* **operations:** analytic boolean for contained curves ([#65](https://github.com/andymai/brepkit/issues/65)) ([49a7568](https://github.com/andymai/brepkit/commit/49a7568236ef8e621e2aa495e29250478eaa0e8c))

## [0.4.2](https://github.com/andymai/brepkit/compare/v0.4.1...v0.4.2) (2026-03-05)


### Bug Fixes

* **measure:** analytic volume for sphere, cylinder, cone, torus ([#62](https://github.com/andymai/brepkit/issues/62)) ([368ec48](https://github.com/andymai/brepkit/commit/368ec4873c09285e6973d0070482781275533127))

## [0.4.1](https://github.com/andymai/brepkit/compare/v0.4.0...v0.4.1) (2026-03-04)


### Bug Fixes

* **ci:** use GitHub App token for release-please ([#58](https://github.com/andymai/brepkit/issues/58)) ([462d6c4](https://github.com/andymai/brepkit/commit/462d6c434721f5e4fe8150112a1d00f2e6e53d5f))
* exclude non-code paths from release-please version bumps ([#54](https://github.com/andymai/brepkit/issues/54)) ([bac08ce](https://github.com/andymai/brepkit/commit/bac08ce3a9076ccf98a7a3ec2a0f97c2036a8970))
* **operations:** fix intersect(box, sphere) 3400× perf regression ([#55](https://github.com/andymai/brepkit/issues/55)) ([5fd0fcc](https://github.com/andymai/brepkit/commit/5fd0fcc119be1c6f38d1e8196503799e51428bbd))
* release-please and npm publish configuration ([#52](https://github.com/andymai/brepkit/issues/52)) ([f6726f1](https://github.com/andymai/brepkit/commit/f6726f1beedbef3ab417912535aff09788146742))
* sphere topology + CDT-constrained NURBS tessellation ([#50](https://github.com/andymai/brepkit/issues/50)) ([6c9b953](https://github.com/andymai/brepkit/commit/6c9b953011d73963f244403094753d3ab19c27f4))
* use simple release type for cargo workspace compatibility ([#56](https://github.com/andymai/brepkit/issues/56)) ([3672800](https://github.com/andymai/brepkit/commit/3672800f5e9b61ee28acbc2566e241d9af31fd42))
* **wasm:** use npm-expected repository URL format in Cargo.toml ([#51](https://github.com/andymai/brepkit/issues/51)) ([97ea812](https://github.com/andymai/brepkit/commit/97ea812893b0a0fadd6d388a04f3d6a48203eeb3))
