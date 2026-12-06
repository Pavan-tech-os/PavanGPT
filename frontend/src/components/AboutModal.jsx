import Modal from "./Modal";

export default function AboutModal({ onClose }) {
  return (
    <Modal title="About PavanGPT" onClose={onClose}>
      <p>
        PavanGPT is a chat application built by Pavan: a React interface and a Python FastAPI
        backend that streams replies. The backend can run either on Pavan&apos;s own GPT-style
        model (trained from scratch in PyTorch) or on Google&apos;s Gemini API.
      </p>
      <p>
        When Gemini is selected, your messages are sent to Google to generate the reply. Replies
        can be wrong, so double-check anything important.
      </p>
      <p className="muted">
        Conversations are saved in this browser (localStorage) so they stay private to this device.
        This is not an account system, and clearing your browser data removes them.
      </p>
    </Modal>
  );
}
