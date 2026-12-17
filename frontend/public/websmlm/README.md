# webSMLM (bundled copy)

`webSMLM.html` is an unmodified copy of [webSMLM](https://github.com/HohlbeinLab/webSMLM) v0.13.7
(commit 6d23fbf, 2026-12-10) by Johannes Hohlbein, MIT licence (`LICENSE`). The STORM app shows it as
a second, independent analysis of the running acquisition; it gets the frames from
`/imswitch/ws/websmlm` (`imswitch/imcontrol/model/websmlm.py`).

To update: replace `webSMLM.html` and `LICENSE`, change the version here, and check that
`src/components/storm/WebSMLMPanel.jsx` still finds the elements it sets (`pxnm`, `gain`,
`camoffset`, `psf`, `liveStreamEnabled`, `liveStreamWsUrl`, `liveStreamConnectBtn`) and the function
`liveStreamPushChunkFile`.
