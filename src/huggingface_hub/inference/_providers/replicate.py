import time
from typing import Any
from urllib.parse import urlparse

from huggingface_hub.hf_api import InferenceProviderMapping
from huggingface_hub.inference._common import RequestParameters, _as_dict, _as_url
from huggingface_hub.inference._providers._common import TaskProviderHelper, filter_none
from huggingface_hub.utils import get_session, hf_raise_for_status
from huggingface_hub.utils.logging import get_logger


logger = get_logger(__name__)

_PROVIDER = "replicate"
_BASE_URL = "https://api.replicate.com"
_POLLING_INTERVAL = 0.5


class ReplicateTask(TaskProviderHelper):
    def __init__(self, task: str):
        super().__init__(provider=_PROVIDER, base_url=_BASE_URL, task=task)

    def _prepare_route(self, mapped_model: str, api_key: str) -> str:
        if ":" in mapped_model:
            return "/v1/predictions"
        return f"/v1/models/{mapped_model}/predictions"

    def _prepare_payload_as_dict(
        self, inputs: Any, parameters: dict, provider_mapping_info: InferenceProviderMapping
    ) -> dict | None:
        mapped_model = provider_mapping_info.provider_id
        payload: dict[str, Any] = {"input": {"prompt": inputs, **filter_none(parameters)}}
        if ":" in mapped_model:
            version = mapped_model.split(":", 1)[1]
            payload["version"] = version
        return payload

    def _poll_until_done(
        self, response_dict: dict[str, Any], request_params: RequestParameters | None
    ) -> dict[str, Any]:
        status = response_dict.get("status")
        match status:
            case "succeeded":
                return response_dict
            case "failed" | "canceled" | "aborted":
                error = response_dict.get("error")
                raise ValueError(
                    f"Replicate prediction {status}: {error}" if error else f"Replicate prediction {status}"
                )
            case None:
                if response_dict.get("output") is not None:
                    return response_dict
                raise ValueError(
                    f"Received malformed response from Replicate API for model {response_dict.get('model')}: missing status and output."
                )
            case "starting" | "processing" | "queued":
                pass
            case _:
                raise ValueError(f"Unknown Replicate prediction status: {status}")

        if request_params is None:
            raise ValueError("A `RequestParameters` object should be provided to poll Replicate predictions.")

        result_url = (response_dict.get("urls") or {}).get("get")
        if isinstance(result_url, str):
            poll_path = urlparse(result_url).path
        elif isinstance(response_dict.get("id"), str):
            poll_path = f"/v1/predictions/{response_dict['id']}"
        else:
            raise ValueError("No polling URL found in Replicate response.")

        parsed_url = urlparse(request_params.url)
        if parsed_url.netloc == "router.huggingface.co":
            base_url = f"{parsed_url.scheme}://{parsed_url.netloc}/replicate"
        else:
            base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"
        poll_url = f"{base_url}{poll_path}"
        poll_headers = {k: v for k, v in request_params.headers.items() if k.lower() != "content-type"}

        logger.info("Processing Replicate prediction, polling for results...")

        while True:
            time.sleep(_POLLING_INTERVAL)
            poll_response = get_session().get(poll_url, headers=poll_headers)
            hf_raise_for_status(poll_response)
            prediction = poll_response.json()

            match prediction.get("status"):
                case "succeeded":
                    return prediction
                case "failed" | "canceled" | "aborted":
                    error = prediction.get("error")
                    pred_status = prediction["status"]
                    raise ValueError(
                        f"Replicate prediction {pred_status}: {error}"
                        if error
                        else f"Replicate prediction {pred_status}"
                    )
                case "starting" | "processing" | "queued":
                    continue
                case unknown:
                    raise ValueError(f"Unknown Replicate prediction status: {unknown}")

    def get_response(self, response: bytes | dict, request_params: RequestParameters | None = None) -> Any:
        response_dict = self._poll_until_done(_as_dict(response), request_params)
        output = response_dict.get("output")
        if isinstance(output, str):
            output_url = output
        elif isinstance(output, list) and output and isinstance(output[0], str):
            output_url = output[0]
        else:
            raise ValueError(f"No output URL in Replicate response for model {response_dict.get('model')}")
        return get_session().get(output_url).content


class ReplicateTextToImageTask(ReplicateTask):
    def __init__(self):
        super().__init__("text-to-image")

    def _prepare_payload_as_dict(
        self, inputs: Any, parameters: dict, provider_mapping_info: InferenceProviderMapping
    ) -> dict | None:
        payload: dict = super()._prepare_payload_as_dict(inputs, parameters, provider_mapping_info)  # type: ignore
        if provider_mapping_info.adapter_weights_path is not None:
            payload["input"]["lora_weights"] = f"https://huggingface.co/{provider_mapping_info.hf_model_id}"
        return payload


class ReplicateTextToSpeechTask(ReplicateTask):
    def __init__(self):
        super().__init__("text-to-speech")

    def _prepare_payload_as_dict(
        self, inputs: Any, parameters: dict, provider_mapping_info: InferenceProviderMapping
    ) -> dict | None:
        payload: dict = super()._prepare_payload_as_dict(inputs, parameters, provider_mapping_info)  # type: ignore
        payload["input"]["text"] = payload["input"].pop("prompt")  # rename "prompt" to "text" for TTS
        return payload


class ReplicateAutomaticSpeechRecognitionTask(ReplicateTask):
    def __init__(self) -> None:
        super().__init__("automatic-speech-recognition")

    def _prepare_payload_as_dict(
        self,
        inputs: Any,
        parameters: dict,
        provider_mapping_info: InferenceProviderMapping,
    ) -> dict | None:
        mapped_model = provider_mapping_info.provider_id
        audio_url = _as_url(inputs, default_mime_type="audio/wav")

        payload: dict[str, Any] = {
            "input": {
                **{"audio": audio_url},
                **filter_none(parameters),
            }
        }

        if ":" in mapped_model:
            payload["version"] = mapped_model.split(":", 1)[1]

        return payload

    def get_response(self, response: bytes | dict, request_params: RequestParameters | None = None) -> Any:
        response_dict = self._poll_until_done(_as_dict(response), request_params)
        output = response_dict.get("output")

        if isinstance(output, str):
            return {"text": output}

        if isinstance(output, list) and output:
            first_item = output[0]
            if isinstance(first_item, str):
                return {"text": first_item}
            if isinstance(first_item, dict):
                output = first_item

        text: str | None = None
        if isinstance(output, dict):
            transcription = output.get("transcription")
            if isinstance(transcription, str):
                text = transcription

            translation = output.get("translation")
            if isinstance(translation, str):
                text = translation

            txt_file = output.get("txt_file")
            if isinstance(txt_file, str):
                text_response = get_session().get(txt_file)
                text_response.raise_for_status()
                text = text_response.text

        if text is not None:
            return {"text": text}

        raise ValueError("Received malformed response from Replicate automatic-speech-recognition API")


class ReplicateImageToImageTask(ReplicateTask):
    def __init__(self):
        super().__init__("image-to-image")

    def _prepare_payload_as_dict(
        self, inputs: Any, parameters: dict, provider_mapping_info: InferenceProviderMapping
    ) -> dict | None:
        image_url = _as_url(inputs, default_mime_type="image/jpeg")

        # Different Replicate models expect the image in different keys
        payload: dict[str, Any] = {
            "input": {
                "image": image_url,
                "images": [image_url],
                "input_image": image_url,
                "input_images": [image_url],
                **filter_none(parameters),
            }
        }
        if provider_mapping_info.adapter == "lora" and provider_mapping_info.adapter_weights_path:
            payload["input"]["lora_weights"] = f"https://huggingface.co/{provider_mapping_info.hf_model_id}"

        mapped_model = provider_mapping_info.provider_id
        if ":" in mapped_model:
            version = mapped_model.split(":", 1)[1]
            payload["version"] = version
        return payload


class ReplicateImageToVideoTask(ReplicateImageToImageTask):
    def __init__(self):
        ReplicateTask.__init__(self, "image-to-video")

    def _prepare_payload_as_dict(
        self, inputs: Any, parameters: dict, provider_mapping_info: InferenceProviderMapping
    ) -> dict | None:
        payload = super()._prepare_payload_as_dict(inputs, parameters, provider_mapping_info)
        if payload is not None and "input" in payload:
            payload["input"].setdefault("first_frame_image", payload["input"]["image"])
        return payload
