use std::sync::Arc;

use strands::Agent;
use strands::conversation_manager::{SlidingWindowConversationManager, SlidingWindowConversationManagerConfig};

fn main() {
    let manager = SlidingWindowConversationManager::new(SlidingWindowConversationManagerConfig::default());
    let _ = Agent::builder().conversation_manager(manager);
    let _ = Agent::builder().conversation_manager(Arc::new(SlidingWindowConversationManager::new(
        SlidingWindowConversationManagerConfig::default(),
    )));
}
