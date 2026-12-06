"use strict";

const chatPanel = $("chat");
chatPanel.hidden = false;
const logLink = chatPanel.querySelector('a[href="#logs/chat"]');
logLink.href = "/api/export/chat";
logLink.download = "chat.log";
logLink.textContent = "Download inference log";
refreshChatModels(location.hash === "#latest" || document.body.dataset.selectCheckpoint ? "latest" : undefined);
