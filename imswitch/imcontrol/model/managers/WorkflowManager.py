from imswitch.imcommon.model import initLogger

from typing import Callable, List, Dict, Any, Optional
import threading
import traceback
import time
class WorkflowManager(object):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__logger = initLogger(self)


    def update(self):
        return None



class WorkflowContext:
    def __init__(self):
        self.data: Dict[str, Any] = {}
        # Stop/pause are backed by events so a paused or sleeping workflow
        # thread wakes up immediately when it is resumed or stopped.
        self._stop_event = threading.Event()
        self._resume_event = threading.Event()
        self._resume_event.set()
        self.current_step_index = 0
        self.event_listeners: Dict[str, List[Callable[[Dict[str, Any]], None]]] = {}
        self.objects: Dict[str, Any] = {}  # Storage for arbitrary objects

    @property
    def should_stop(self) -> bool:
        return self._stop_event.is_set()

    @should_stop.setter
    def should_stop(self, value: bool):
        if value:
            self._stop_event.set()
            self._resume_event.set()  # a paused thread must wake up to exit
        else:
            self._stop_event.clear()

    @property
    def should_pause(self) -> bool:
        return not self._resume_event.is_set()

    @should_pause.setter
    def should_pause(self, value: bool):
        if value:
            self._resume_event.clear()
        else:
            self._resume_event.set()

    def set_metadata(self, key: str, value: Any):
        self.data[key] = value

    def get_metadata(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set_object(self, key: str, obj: Any):
        self.objects[key] = obj

    def get_object(self, key: str) -> Any:
        return self.objects.get(key)

    def remove_object(self, key: str):
        if key in self.objects:
            del self.objects[key]

    def store_step_result(self, step_id: str, metadata: Dict[str, Any]):
        # Only keep lightweight metadata; drop large payloads (e.g. numpy
        # frames) to prevent unbounded RAM growth during long experiments.
        metadata.pop("result", None)
        metadata.pop("pre_result", None)
        metadata.pop("post_result", None)
        self.data[step_id] = metadata

    def get_step_result(self, step_id: str) -> Optional[Dict[str, Any]]:
        return self.data.get(step_id)

    def update_metadata(self, step_id: str, key: str, value: Any):
        if step_id not in self.data:
            self.data[step_id] = {}
        self.data[step_id][key] = value

    def on(self, event_name: str, callback: Callable[[Dict[str, Any]], None]):
        self.event_listeners.setdefault(event_name, []).append(callback)

    def emit_event(self, event_name: str, payload: Dict[str, Any]):
        for cb in self.event_listeners.get(event_name, []):
            cb(payload)

    def request_stop(self):
        self.should_stop = True

    def request_pause(self):
        self.should_pause = True

    def request_resume(self):
        self.should_pause = False

    def wait_if_paused(self):
        """Block while paused. Returns False if a stop was requested."""
        while not self._resume_event.wait(timeout=0.5):
            if self.should_stop:
                return False
        return not self.should_stop

    def sleep(self, seconds: float) -> bool:
        """Sleep that returns early on stop. Returns False if interrupted."""
        if seconds is None or seconds <= 0:
            return not self.should_stop
        return not self._stop_event.wait(timeout=seconds)

class WorkflowStep:
    def __init__(
        self,
        name: str,
        main_func: Callable[..., Any],
        main_params: Dict[str, Any],
        step_id: str,
        pre_funcs: Optional[List[Callable[..., Any]]] = None,
        pre_params: Optional[Dict[str, Any]] = None,
        post_funcs: Optional[List[Callable[..., Any]]] = None,
        post_params: Optional[Dict[str, Any]] = None,
    ):
        self.name = name
        self.main_func = main_func
        self.main_params = main_params
        self.step_id = step_id
        self.pre_funcs = pre_funcs or []
        self.pre_params = pre_params or {}
        self.post_funcs = post_funcs or []
        self.post_params = post_params or {}
        # Allowing retries handling (if provided in main_params)
        self.max_retries = self.main_params.pop("max_retries", 0)
        self.__logger = initLogger(self)

    def run(self, context: WorkflowContext):
        if context.should_stop:
            return None  # Don't run if stop requested

        # Merge params for pre and post functions
        # We'll pass metadata and context, plus pre/post_params
        # This lets pre/post funcs accept flexible arguments
        metadata = {
            "step_id": self.step_id,
            **self.main_params,
        }

        # Emit event before step starts
        context.emit_event("progress", {"status": "started", "step_id": self.step_id, "name": self.name})

        # Run pre-processing functions
        metadata["pre_result"] = []
        pre_start = time.time()
        for f in self.pre_funcs:
            # Merge context, metadata and pre_params
            merged_pre_params = {**self.pre_params, "context": context, "metadata": metadata}
            result = f(**merged_pre_params)
            metadata["pre_result"].append(result)
            if context.should_stop:
                return None
        metadata["pre_time"] = time.time() - pre_start

        # Run main function with error handling and retries
        retries = self.max_retries
        while True:
            main_start = time.time()
            try:
                result = self.main_func(**self.main_params)
                metadata["result"] = result
                metadata["main_time"] = time.time() - main_start
                break
            except Exception as e:
                if context.should_stop:
                    # e.g. the move that the way back to the start replaced: part of the Stop
                    self.__logger.info(f"Step {self.name} ended by the stop: {e}")
                    return None
                print(e)
                metadata["error"] = str(e)
                metadata["traceback"] = traceback.format_exc()
                if retries > 0:
                    retries -= 1
                    # Optionally emit event about retry
                    context.emit_event("progress", {"status": "retrying", "step_id": self.step_id})
                else:
                    # No more retries, stop workflow or handle gracefully
                    context.should_stop = True
                    context.store_step_result(self.step_id, metadata)
                    context.emit_event("progress", {"status": "failed", "step_id": self.step_id,
                                                    "name": self.name, "error": str(e)})
                    return None

        # Run post-processing functions
        metadata["post_result"] = []
        post_start = time.time()
        for f in self.post_funcs:
            merged_post_params = {**self.post_params, "context": context, "metadata": metadata}
            result = f(**merged_post_params)
            metadata["post_result"].append(result)
            if context.should_stop:
                return None
        metadata["post_time"] = time.time() - post_start


        # Store final metadata in the context
        context.store_step_result(self.step_id, metadata)

        if 1:
            # print the timings from pre/post functions
            pre_time = metadata["pre_time"]
            post_time = metadata["post_time"]
            main_time = metadata["main_time"]
            total_time = pre_time + post_time + main_time
            self.__logger.info(f"Step {self.name} ({self.step_id}) completed in {total_time:.2f}s (pre: {pre_time:.2f}s, main: {main_time:.2f}s, post: {post_time:.2f}s)")

        # Emit event that step completed. Include the per-phase timings so
        # listeners (e.g. ExperimentController) can build a timing report — the
        # context data itself is cleared when the workflow finishes.
        context.emit_event("progress", {
            "status": "completed",
            "step_id": context.current_step_index,
            "name": self.name,
            "total_step_number": context.total_step_number,
            "pre_time": metadata.get("pre_time", 0.0),
            "main_time": metadata.get("main_time", 0.0),
            "post_time": metadata.get("post_time", 0.0),
        })
        return  metadata

class Workflow:
    def __init__(self, steps: List[WorkflowStep], manager: Optional["WorkflowManager"] = None):
        self.steps = steps
        self.manager = manager  # so we know who to notify

    def run(self, context: Optional[WorkflowContext] = None):
        try:
            context = context or WorkflowContext()
            context.total_step_number = len(self.steps)
            step = None
            for i in range(context.current_step_index, len(self.steps)):
                # Pause checkpoint between steps; returns False on stop.
                if not context.wait_if_paused():
                    break
                step = self.steps[i]
                step.run(context)
                context.current_step_index = i + 1
            return context
        except Exception as e:
            print("Error in step: " + (step.name if step is not None else "<none>"))
            print(e)
            # print the full stack trace
            traceback.print_exc()
            context.emit_event("progress", {"status": "failed", "error": str(e), "traceback": traceback.format_exc()})
            # stop the workflow if an exception occurs
            return context

    def run_in_background(self, context: Optional[WorkflowContext] = None):
        context = context or WorkflowContext()
        def background_run():
            try:
                self.run(context)
            finally:
                if self.manager:
                    self.manager.workflow_finished(self, context)
        t = threading.Thread(target=background_run)
        t.start()
        return context, t



########################################
# A Global WorkflowsManager to handle states
########################################

class WorkflowsManager:
    _instance = None

    @staticmethod
    def instance():
        if WorkflowsManager._instance is None:
            WorkflowsManager._instance = WorkflowsManager()
        return WorkflowsManager._instance

    def __init__(self):
        self.current_workflow = None
        self.current_context = None
        self.current_thread = None

    def start_workflow(self, wf: Workflow, context: WorkflowContext):
        if self.current_workflow is not None:
            if self.get_status()["status"] == "stopping":
                self.current_workflow = None
                self.current_context = None
                self.current_thread = None
            else:
                raise RuntimeError("A workflow is already running. Stop or wait before starting another one.")
        self.current_workflow = wf
        self.current_context, self.current_thread = wf.run_in_background(context)
        return {"status": "started"}

    def pause_workflow(self):
        if self.current_context is None:
            return {"status": "no_workflow"}
        self.current_context.request_pause()
        return {"status": "paused"}

    def resume_workflow(self):
        if self.current_context is None:
            return {"status": "no_workflow"}
        self.current_context.request_resume()
        return {"status": "resumed"}

    def stop_workflow(self):
        if self.current_context is None:
            return {"status": "no_workflow"}
        self.current_context.request_stop()
        return {"status": "stopping"}

    def workflow_finished(self, workflow: Workflow, context: WorkflowContext):
        # Check if the finished workflow is the current one
        if self.current_workflow == workflow:
            # Clear accumulated step results to free memory (frame arrays, etc.)
            if self.current_context is not None:
                self.current_context.data.clear()
                self.current_context.objects.clear()
            self.current_workflow = None
            self.current_context = None
            self.current_thread = None
        # Possibly do more cleanup if needed


    def get_status(self):
        if not hasattr(self, "current_context") or self.current_context is None:
            return {"status": "idle"}
        if self.current_context.should_stop:
            return {"status": "stopping"}
        if self.current_context.should_pause:
            return {"status": "paused"}
        return {"status": "running"}


# Copyright (C) 2020-2024 ImSwitch developers
# This file is part of ImSwitch.
#
# ImSwitch is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# ImSwitch is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
